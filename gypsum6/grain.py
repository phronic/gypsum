"""Grain: interpolate affordable travel and a centered downhill chord.

For unit force q and centered weights c, a=max(0,<q,c>) is a length:
stepping -a*q minimizes squared distance to the *fixed* tile mean along
this ray. Trust this chord in proportion to its squared radial cosine t.
Spend at most min(a,sqrt(B*a)) on it, where B is the affordable proposal
norm discounted by relative force. Thus even the extra travel vanishes
with B, but strong radial evidence can produce more than B of contraction.

The ordinary proposal is mixed with steepest descent by its positive
cosine k. Per unit B, downhill projection is 1-k+k^2 >= 3/4 (or 1 if
uphill). The resulting displacement d has norm <= (1-t)B + t*min(a,
sqrt(B*a)). Centered shrinkage costs at most half its downhill projection,
so the final norm is <= 1.5 times that bound and at least half of the
linearized downhill work remains. This is not a bound on Hessian work.
"""
import torch

from .aquila import tl, triton


def settings(variant):
    return dict(clock='relative force against a fading peak', retention=2047/2048,
                displacement='radial-cosine mixture with a downhill chord')


def apply(w, g, u, oldmag, mag, memory, nr, nc, lr, shrink, variant):
    axes = (-2, -1)
    peak = torch.maximum(memory, oldmag)
    new = torch.maximum(mag, torch.where(mag > 0, (2047/2048)*peak, peak))
    relative = mag / torch.where(new > 0, new, 1.)
    q = g / torch.where(mag > 0, mag, 1.)
    live = ((torch.arange(w.shape[-2], device=w.device)[:, None] < nr) &
            (torch.arange(w.shape[-1], device=w.device) < nc))
    x = torch.where(live, w - w[..., :1, :1], 0.)
    c = torch.where(live, x - x.sum(axes, True)/(nr*nc), 0.)
    spread = torch.linalg.vector_norm(c, dim=axes, keepdim=True)
    length = torch.linalg.vector_norm(u, dim=axes, keepdim=True)
    k = (-(u*q).sum(axes, True)/torch.where(length > 0, length, 1.)).clamp(0., 1.)
    a = (c*q).sum(axes, True).clamp_min(0.)
    den = torch.where(spread > 0, spread, 1.)
    t = (a/den).clamp_max(1.).square()
    budget = length*relative
    chord = torch.minimum(a, budget).sqrt()*a.sqrt()
    direct = (1.-t)*(1.-k)*budget + t*chord
    d = ((1.-t)*relative*k)*u - direct*q
    h = (1.-t)*budget*k.square() + direct
    spring = (.5*h/den).clamp_max(shrink)
    return w + (d - spring*c), new


if triton is not None:
    @triton.jit
    def fused(w, g, u, oldmag, mag, memory, nr, nc, lr, shrink, VARIANT: tl.constexpr):
        peak = tl.maximum(memory, oldmag)
        new = tl.maximum(mag, tl.where(mag > 0., (2047./2048.)*peak, peak))
        relative = mag / tl.where(new > 0., new, 1.)
        q = g / tl.where(mag > 0., mag, 1.)
        i, j = tl.arange(0, 16)[:, None], tl.arange(0, 64)[None, :]
        live = (i < nr) & (j < nc)
        origin = tl.sum(tl.where((i == 0) & (j == 0), w, 0.), axis=None)
        x = tl.where(live, w-origin, 0.)
        c = tl.where(live, x-tl.sum(x, axis=None)/(nr*nc), 0.)
        spread = tl.sqrt(tl.sum(c*c, axis=None))
        length = tl.sqrt(tl.sum(u*u, axis=None))
        k = tl.minimum(1., tl.maximum(0., -tl.sum(u*q, axis=None)/tl.where(length > 0., length, 1.)))
        a = tl.maximum(0., tl.sum(c*q, axis=None))
        den = tl.where(spread > 0., spread, 1.)
        cos = tl.minimum(1., a/den)
        t = cos*cos
        budget = length*relative
        chord = tl.sqrt(tl.minimum(a, budget))*tl.sqrt(a)
        direct = (1.-t)*(1.-k)*budget + t*chord
        d = ((1.-t)*relative*k)*u-direct*q
        h = (1.-t)*budget*k*k + direct
        spring = tl.minimum(shrink, .5*h/den)
        return w + (d-spring*c), new
