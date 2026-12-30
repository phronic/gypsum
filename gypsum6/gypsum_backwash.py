"""Backwash: restore a bounded downhill proposal on temporal opposition."""

import torch

from .aquila import triton, tl


def apply(delta, grad, old, peer, rate):
    # Each peak prices its own row; their ratio below uses only comparable
    # local observations. The simultaneous peer has no temporal vote.
    gp = grad.abs().amax(-1, keepdim=True)
    hp = old.abs().amax(-1, keepdim=True)
    g = grad / torch.where(gp > 0, gp, 1.)
    h = old / torch.where(hp > 0, hp, 1.)
    gg = g.square().sum(-1, keepdim=True)
    hh = h.square().sum(-1, keepdim=True)
    cross = (g * h).sum(-1, keepdim=True).clamp_max(0.)
    # Squared projection fraction: a right angle has zero value AND slope.
    norm = gg * hh
    oppose = (cross.square() / torch.where(norm > 0, norm, 1.)).clamp_max(1.)

    # A returning force at least as strong as history has full authority;
    # otherwise use their squared amplitude overlap, 1-((h-g)/(h+g))².
    # Factoring it as 4t/(1+t)² avoids cancellation near silence.
    t = torch.minimum(gp, hp) / torch.where(hp > 0, hp, 1.)
    authority = torch.where(gp >= hp, (gp > 0).to(g.dtype), 4. * t / (1. + t).square())
    radius = torch.as_tensor(abs(rate), dtype=g.dtype, device=g.device)
    scale = torch.maximum(delta.abs(), radius)
    # Compactify d/r as d/(r+|d|), tangent to the unmodified step at zero.
    scale = torch.where(scale > 0, scale, 1.)
    d = delta / scale
    den = radius / scale + d.abs()
    base = d / torch.where(den > 0, den, 1.)
    return (radius * authority) * ((1. - oppose) * base - oppose * g)


if triton is not None:
    @triton.jit
    def fused(delta, grad, old, peer, rate):
        gp = tl.max(tl.abs(grad), 1)
        hp = tl.max(tl.abs(old), 1)
        g = grad / tl.where(gp > 0., gp, 1.)[:, None]
        h = old / tl.where(hp > 0., hp, 1.)[:, None]
        gg = tl.sum(g*g, 1)
        hh = tl.sum(h*h, 1)
        cross = tl.minimum(tl.sum(g*h, 1), 0.)
        norm = gg*hh
        oppose = tl.minimum(cross*cross / tl.where(norm > 0., norm, 1.), 1.)
        t = tl.minimum(gp, hp) / tl.where(hp > 0., hp, 1.)
        authority = tl.where(gp >= hp, (gp > 0.).to(grad.dtype), 4.*t / ((1.+t)*(1.+t)))
        radius = tl.abs(rate)
        scale = tl.maximum(tl.abs(delta), radius)
        scale = tl.where(scale > 0., scale, 1.)
        d = delta / scale
        den = radius / scale + tl.abs(d)
        base = d / tl.where(den > 0., den, 1.)
        return (radius*authority)[:, None] * ((1.-oppose)[:, None]*base - oppose[:, None]*g)
