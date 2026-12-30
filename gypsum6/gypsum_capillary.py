"""Redistribute row travel allowances, not directions, between simultaneous contacts.

With a,b live rows in the two panels, a*b/(a+b) is their series
conductance (each live row is a parallel unit channel). Drive it by the
relative density difference (b-a)/(a+b). Dividing the resulting flux by a
assigns t=b*(b-a)/(a+b)^2 to each own contact. Exchanging the populations
reverses the total transfer exactly. Either absent population closes the link.
"""
import torch

from .aquila import triton, tl


def apply(delta, grad, old, peer, rate):
    peak = grad.abs().amax(-1, keepdim=True)
    active = peak > 0
    a = active.sum(-2, keepdim=True, dtype=delta.dtype)
    b = peer.ne(0).any(-1, keepdim=True).sum(-2, keepdim=True, dtype=delta.dtype)
    total = (a + b).clamp_min(1)
    t = (b / total) * ((b - a) / total) * active

    # One unit of row pressure buys one rate of peak-coordinate travel. Clip
    # radially to preserve the proposal's geometry; never divide by rate.
    radius = abs(rate)
    size = delta.abs().amax(-1, keepdim=True)
    clipped = size > radius
    move = torch.where(clipped, (delta / torch.where(clipped, size, 1.)) * radius, delta)
    downhill = grad / torch.where(active, peak, 1.)
    # A donor discounts its own proposal; a recipient spends its additional
    # allowance on *current local* evidence even if its old motion is stale.
    move = move * (1 + t.clamp_max(0)) - downhill * (radius * t.clamp_min(0))
    return torch.where(active | old.ne(0).any(-1, keepdim=True), move, 0.)


if triton is not None:
    @triton.jit
    def fused(delta, grad, old, peer, rate):
        peak = tl.max(tl.abs(grad), 1)
        active = peak > 0
        a = tl.sum(active.to(delta.dtype), 0)
        b = tl.sum((tl.max(tl.abs(peer), 1) > 0).to(delta.dtype), 0)
        total = tl.maximum(1., a + b)
        t = (b / total) * ((b - a) / total) * active
        radius = tl.abs(rate)
        size = tl.max(tl.abs(delta), 1)
        clipped = size > radius
        move = delta / tl.where(clipped, size, 1.)[:, None] * tl.where(clipped, radius, 1.)[:, None]
        downhill = grad / tl.where(active, peak, 1.)[:, None]
        move = move * (1. + tl.minimum(t, 0.))[:, None] - downhill * (radius * tl.maximum(t, 0.))[:, None]
        return tl.where((active | (tl.max(tl.abs(old), 1) > 0))[:, None], move, 0.)
