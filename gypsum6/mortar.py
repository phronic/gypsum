"""A local receipt with no new state beyond the leaky force envelope.

Write a for the last gradient RMS. The mass C = sum(min(abs(g),a))/sqrt(N)
cannot exceed the last L2 magnitude. More strongly, if only f of the lanes
are live now it cannot exceed f times that magnitude, however large the
new pulse. This charges a narrower burst less than simply taking the min
of two norms. The original motion, including decay, spends one receipt.
"""
import sys

import torch
from .aquila import tl, triton
from .gypsite import Gypsite


def settings(v):
    return dict(signal='mean amplitude clipped at previous lane RMS', headroom=2.5 if v==2 else 2.,
                retention=1. if v==1 else 2047/2048, drive_exponent=2, spring_exponent=1 if v==3 else 2)


def apply(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,variant):
    scale = (nr*nc).rsqrt()
    amount = (g.abs()*scale).clamp_max(oldmag/(nr*nc)).sum((-2,-1),True)
    high = memory if variant==1 else torch.where(mag>0,memory*(2047/2048),memory)
    new = torch.maximum(high,amount)
    fraction = amount/torch.where(new>0,new,1.)
    x = torch.where(new>0,((2.5 if variant==2 else 2.)*fraction).clamp_max(1.),(mag>0).to(g.dtype))
    power = x.square()
    return (1.-shrink*(x if variant==3 else power))*w+power*u,new


if triton is not None:
    @triton.jit
    def fused(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,VARIANT:tl.constexpr):
        count = (nr*nc).to(tl.float32)
        amount = tl.sum(tl.minimum(tl.abs(g)*tl.rsqrt(count),oldmag/count),axis=None)
        if VARIANT==1:
            high = memory
        else:
            high = tl.where(mag>0.,memory*(2047./2048.),memory)
        new = tl.maximum(high,amount)
        fraction = amount/tl.where(new>0.,new,1.)
        if VARIANT==2:
            x = tl.minimum(1.,2.5*fraction)
        else:
            x = tl.minimum(1.,2.*fraction)
        x = tl.where(new>0.,x,(mag>0.).to(tl.float32))
        power = x*x
        if VARIANT==3:
            spring = x
        else:
            spring = power
        return (1.-shrink*spring)*w+power*u,new


class Mortar(Gypsite):
    _force = sys.modules[__name__]
    _limit = 4.*.05**2


class MortarSlow(Mortar):
    _limit = 2.*.05**2


class MortarFast(Mortar):
    _limit = 8.*.05**2


class MortarFixed(Mortar):
    _variant = 1


class MortarOpen(Mortar):
    _variant = 2


class MortarPull(Mortar):
    _variant = 3
