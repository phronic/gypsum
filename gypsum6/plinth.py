"""Plinth: fund differential decay with downhill travel, not distance from zero."""
import sys

import torch

from .alabaster import Alabaster
from .aquila import tl, triton


def settings(variant):
    return dict(clock='confirmed L2 power', retention=2047/2048,
                displacement='downhill cosine; half the downhill projection funds centered decay')


def apply(w, g, u, oldmag, mag, memory, nr, nc, lr, shrink, variant):
    axes = (-2, -1)
    funded = torch.minimum(oldmag, mag)
    new = torch.maximum(funded, torch.where(mag > 0, memory * (2047/2048), memory))
    ratio = (2 * (funded / torch.where(new > 0, new, 1.))).clamp_max(1.)
    power = torch.where(new > 0, ratio.square(), (mag > 0).to(g.dtype))

    # Put the spring in the tangent plane of constant tile mean. Padding
    # carries no mass, even if a live weight also happens to be exactly zero.
    rows = torch.arange(w.shape[-2], device=w.device)[:, None] < nr
    cols = torch.arange(w.shape[-1], device=w.device) < nc
    c = torch.where(rows & cols, w - w.sum(axes, True) / (nr*nc), 0.)
    spread = torch.linalg.vector_norm(c, dim=axes, keepdim=True)
    length = torch.linalg.vector_norm(u, dim=axes, keepdim=True)
    # h = downhill component of the proposed travel. By Cauchy-Schwarz,
    # a spring of length <= h/2 cannot consume more than half its work.
    h = -(u * (g / torch.where(mag > 0, mag, 1.))).sum(axes, True).clamp_max(0.)
    spring = (0.5*h / torch.where(spread > 0, spread, 1.)).clamp_max(shrink)
    cosine = (h / torch.where(length > 0, length, 1.)).clamp_max(1.)
    return w + (power*cosine) * (u - spring*c), new


if triton is not None:
    @triton.jit
    def fused(w, g, u, oldmag, mag, memory, nr, nc, lr, shrink, VARIANT: tl.constexpr):
        funded = tl.minimum(oldmag, mag)
        new = tl.maximum(funded, tl.where(mag > 0., memory*(2047./2048.), memory))
        ratio = tl.minimum(1., 2.*(funded/tl.where(new > 0., new, 1.)))
        power = tl.where(new > 0., ratio*ratio, (mag > 0.).to(tl.float32))
        live = (tl.arange(0,16)[:,None] < nr) & (tl.arange(0,64)[None,:] < nc)
        c = tl.where(live, w - tl.sum(w, axis=None)/(nr*nc), 0.)
        ss = tl.sum(c*c, axis=None)
        uu = tl.sum(u*u, axis=None)
        h = tl.maximum(0., -tl.sum(u*(g/tl.where(mag > 0., mag, 1.)), axis=None))
        spring = tl.minimum(shrink, .5*h*tl.rsqrt(tl.where(ss > 0., ss, 1.)))
        cosine = tl.minimum(1., h*tl.rsqrt(tl.where(uu > 0., uu, 1.)))
        return w + (power*cosine)*(u - spring*c), new


class Plinth(Alabaster):
    """Gypsum matrix proposals with translation-invariant, work-limited erosion."""
    _rule = sys.modules[__name__]
