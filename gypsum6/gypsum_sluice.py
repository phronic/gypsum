"""Spend one innovation's worth of downhill contact, not its full extrapolation.

Unanchored strip pairs only. Unit-normalized coordinates make local travel
comparable. Accumulate independent contacts in quadrature over the mean's
memory, then put that price in series with half a renewal. Even a completely
unobserved peer cannot authorize motion on a silent row.
"""
import sys

import torch

from .aquila import tl, triton
from .gypsum_contact import _Contact


def apply(delta, grad, old, peer, rate):
    peak = grad.abs().amax(-1, keepdim=True)
    active = peak > 0
    seen = active.sum(-2, keepdim=True, dtype=grad.dtype).clamp_min(1.)
    other = peer.ne(0.).any(-1, keepdim=True).sum(-2, keepdim=True, dtype=grad.dtype)
    unit = grad / torch.where(active, peak, 1.)
    mass = unit.square().sum(-1, keepdim=True).clamp_min(1.)
    # One isolated coefficient earns no credit for missing neighbours.
    coverage = 1. + (other / seen - 1.).clamp_min(0.) * (1. - mass.reciprocal())
    price = abs(rate)
    radius = .025 * (price / (price + .025 * (.05 / coverage).sqrt()))
    ref = torch.maximum(peak, old.abs().amax(-1, keepdim=True))
    return -radius * (grad / torch.where(ref > 0., ref, 1.))


if triton is not None:
    @triton.jit
    def fused(delta, grad, old, peer, rate):
        peak = tl.max(tl.abs(grad), 1)
        active = peak > 0.
        seen = tl.maximum(1., tl.sum(active.to(tl.float32), 0))
        other = tl.sum((tl.max(tl.abs(peer), 1) > 0.).to(tl.float32), 0)
        unit = grad / tl.where(active, peak, 1.)[:, None]
        mass = tl.maximum(1., tl.sum(unit * unit, 1))
        coverage = 1. + tl.maximum(0., other / seen - 1.) * (1. - 1. / mass)
        price = tl.abs(rate)
        radius = .025 * (price / (price + .025 * tl.sqrt(.05 / coverage)))
        ref = tl.maximum(peak, tl.max(tl.abs(old), 1))
        return -radius[:, None] * (grad / tl.where(ref > 0., ref, 1.)[:, None])


class Sluice(_Contact):
    _contact = sys.modules[__name__]
