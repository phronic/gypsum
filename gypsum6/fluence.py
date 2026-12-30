"""Time change for the entire Gypsum displacement, including weight decay.

A single big gradient cannot fund a new peak. The weaker of two adjacent
observations buys travel, measured against a slowly leaking envelope. In
particular, decay cannot keep consuming a fitted tile during silence. The
moment estimator itself stays on the original clock, so a persistent change
of units can re-open the response. There is no loss or step input.
"""
import torch
from .aquila import tl, triton


def settings(variant):
    return dict(signal='adjacent L2' if variant == 1 else 'L1 / sqrt(live) capped by preceding L2',
                active_retention=2047/2048, full_at=(1. if variant == 2 else .5),
                time_change='square, joint drive and decay; silence does not age the envelope')


def apply(w, g, u, oldmag, mag, memory, nr, nc, lr, shrink, variant):
    amplitude = mag if variant == 1 else g.abs().sum((-2,-1), True) * (nr*nc).rsqrt()
    funded = torch.minimum(oldmag, amplitude)
    new = torch.maximum(funded, torch.where(mag > 0, memory * (2047/2048), memory))
    target = new if variant == 2 else new*.5
    ratio = funded / torch.where(target > 0, target, 1.)
    power = torch.where(target > 0, ratio.clamp_max(1.).square(), (mag > 0).to(g.dtype))
    return (1.-shrink*power)*w + power*u, new


if triton is not None:
    @triton.jit
    def fused(w, g, u, oldmag, mag, memory, nr, nc, lr, shrink, VARIANT: tl.constexpr):
        if VARIANT == 1:
            amplitude = mag
        else:
            amplitude = tl.sum(tl.abs(g), axis=None)*tl.rsqrt((nr*nc).to(tl.float32))
        funded = tl.minimum(oldmag, amplitude)
        new = tl.maximum(funded, tl.where(mag > 0., memory*(2047./2048.), memory))
        if VARIANT == 2:
            target = new
        else:
            target = new*.5
        ratio = tl.minimum(1., funded/tl.where(target > 0., target, 1.))
        power = tl.where(target > 0., ratio*ratio, (mag > 0.).to(tl.float32))
        return (1.-shrink*power)*w + power*u, new
