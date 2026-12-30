"""Buy exploration before trusting a collapsed tile.

Pay for the guard with actual local contraction. While unfunded, the
auxiliary coordinate is a nonpositive integrated spend, not an amplitude.
After the handoff it is a strictly positive force envelope. This lets the
operator escape a high-confidence fit before its normalizer closes, with
one kernel and one scalar per tile. Silence neither bills nor erodes it.
"""
import math
import sys

import torch

from .aquila import tl, triton
from . import fluence
from .shale import ShaleFull


# In units of approximately one e-fold of contraction. The transition
# depends on actual billed shrink after the global clock, never update count.
_BILLS = (math.log(20.),math.log(10.),math.log(5.),math.log(40.),math.log(2.))


def settings(variant):
    return dict(fluence.settings(0),exploration_bill=_BILLS[variant],
                payment='sum of realized shrink on active tiles')


def apply(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,variant):
    protected,peak = fluence.apply(w,g,u,oldmag,mag,memory.clamp_min(0.),nr,nc,lr,shrink,0)
    spent = -memory + shrink
    pending = (memory<=0.) & (spent<_BILLS[variant])
    out = torch.where(pending,(1.-shrink)*w+u,protected)
    next_memory = torch.where(pending,-spent,peak.clamp_min(2.**-126))
    return torch.where(mag>0,out,w),torch.where(mag>0,next_memory,memory)


if triton is not None:
    _TABLE = tl.constexpr(_BILLS)

    @triton.jit
    def fused(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,VARIANT:tl.constexpr):
        bill: tl.constexpr = _TABLE[VARIANT]
        protected,peak = fluence.fused(w,g,u,oldmag,mag,tl.maximum(memory,0.),nr,nc,lr,shrink,0)
        spent = -memory+shrink
        pending = (memory<=0.) & (spent<bill)
        out = tl.where(pending,(1.-shrink)*w+u,protected)
        next_memory = tl.where(pending,-spent,tl.maximum(peak,1.1754943508222875e-38))
        return tl.where(mag>0.,out,w),tl.where(mag>0.,next_memory,memory)


class Fresco(ShaleFull):
    _force = sys.modules[__name__]


class FrescoQuick(Fresco):
    _variant = 1


class FrescoShort(Fresco):
    _variant = 2


class FrescoLate(Fresco):
    _variant = 3


class FrescoHalf(Fresco):
    _variant = 4
