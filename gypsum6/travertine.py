"""Bounded, gradient-facing motion for unpriced multirow strips."""
import torch
import torch.nn.functional as F

from . import aquila as a
from .aquila import tl, triton


def settings(variant):
    if variant not in (0, 1):
        raise ValueError('Travertine variant must be 0 or 1')
    return {'instant_price': ('coordinate', 'strip_rms')[variant]}


def reference(p, g, m, rms, n, d, rate, shrink, corr, variant):
    """In-place no-grad reference. Rows and 128-wide strips follow Aquila layout."""
    if variant not in (0, 1):
        raise ValueError('Travertine variant must be 0 or 1')
    g = g.to(m.dtype)
    # Use the old EMA only within the signed interval from zero to today's
    # gradient. Preserve the unprojected EMA for future observations.
    carry = torch.maximum(torch.minimum(m, g.clamp_min(0)), g.clamp_max(0))
    f = a._tiles(.81 * carry + .19 * g, n, d, 16, 128)
    m.mul_(.9).add_(g, alpha=.1)
    grad = a._tiles(g, n, d, 16, 128)
    h, k = grad.shape[:2]
    nc = (d - 128 * torch.arange(k, device=p.device)).clamp_max(128)
    peak = grad.abs().amax(-1, keepdim=True)
    z = grad / a._safe(peak)
    norm = z.norm(dim=-1, keepdim=True)
    sample = peak * (norm / nc.to(m.dtype).sqrt()[None, :, None, None])
    rms.mul_(.95).add_(sample.squeeze(-1).transpose(1, 2).reshape(-1, k)[:n], alpha=.05)
    s = F.pad(rms, (0, 0, 0, -n % 16)) if n % 16 else rms
    history = corr * s.reshape(h, 16, k).transpose(1, 2).unsqueeze(-1)
    price = torch.maximum(history, sample).clamp_min_(1.e-8)
    if variant == 0:
        price = torch.maximum(price, grad.abs())
    if d == 1:
        discount = (peak != 0).sum(-2, keepdim=True).clamp_min(1).to(m.dtype).reciprocal()
    else:
        x = z / a._safe(norm)
        charge = (x * (x.sum(-2, keepdim=True) - x)).sum(-1, keepdim=True).clamp_min_(0.)
        discount = (1. + charge).rsqrt()
    move = (.5385164807134504 * rate) * ((f / price) * discount)
    w = a._tiles(p.to(m.dtype), n, d, 16, 128)
    # Pay decay out of the current coordinate's motion, never out of a
    # neighbour's. Even under translation the net step is gradient-facing.
    limit = .5 * move.abs()
    pull = torch.clamp(shrink * w, -limit, limit)
    p.copy_(a._restore(w - (move + pull), p, n, d))


if triton is not None:
    @triton.jit
    def chart(grad, old, s, w, mask_row, nr, nc, d, rate, shrink, corr, VARIANT: tl.constexpr):
        carry = tl.maximum(tl.minimum(old, tl.maximum(0., grad)), tl.minimum(0., grad))
        f = .81 * carry + .19 * grad
        m = .9 * old + .1 * grad
        peak = tl.max(tl.abs(grad), 1)
        z = grad / tl.where(peak > 0., peak, 1.)[:, None]
        norm = tl.sqrt(tl.sum(z*z, 1))
        sample = peak * (norm / tl.sqrt(nc.to(tl.float32)))
        rms = .95 * tl.load(s, mask_row, 0.) + .05 * sample
        tl.store(s, rms, mask_row)
        price = tl.maximum(1.e-8, tl.maximum(corr * rms, sample))[:, None]
        if VARIANT == 0:
            price = tl.maximum(price, tl.abs(grad))
        if d == 1:
            scalar_discount = 1. / tl.maximum(1., tl.sum((peak != 0.).to(tl.float32), 0))
            move = (.5385164807134504 * rate) * ((f / price) * scalar_discount)
        else:
            x = z / tl.where(norm > 0., norm, 1.)[:, None]
            charge = tl.maximum(0., tl.sum(x * (tl.sum(x, 0)[None, :] - x), 1))
            discount = tl.rsqrt(1. + charge)
            move = (.5385164807134504 * rate) * ((f / price) * discount[:, None])
        limit = .5 * tl.abs(move)
        pull = tl.maximum(-limit, tl.minimum(limit, shrink * w))
        return m, w - (move + pull)
