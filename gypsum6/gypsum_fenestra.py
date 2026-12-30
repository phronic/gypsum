"""Can resolved downhill work reopen a stale envelope without undoing a fit?

Preserve the exploration bill and the forecast. Once the bill is paid,
relax only the positive log-gap above twice the supported force. Mobility
and the spring still use one common multiplier. No additional tile state.
"""
import sys

import torch

from .aquila import tl, triton
from . import fresco
from .gypsum2 import _AMPLITUDE, _OVERDRIVE, _REFRESH
from .gypsum4 import Gypsum4
from .gypsum_undertow import Current


def apply(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,variant):
    local = g.abs().sum((-2,-1),True)*(nr*nc).rsqrt()
    funded = torch.minimum(oldmag,local)
    direction = g/torch.where(mag>0.,mag,1.)
    work = -(u*direction).sum((-2,-1),True)
    energy = u.square().sum((-2,-1),True)
    agreement = (work.clamp_min(0.).square()/torch.where(energy>0.,energy,1.)).clamp_max(1.)
    stable = torch.minimum(mag,oldmag)/(torch.maximum(mag,oldmag)+1.e-7)
    rate = _REFRESH*stable.square()*agreement
    gap = (memory.clamp_min(2.**-126).log2()-funded.clamp_min(2.**-126).log2()-1.).clamp_min(0.)
    memory = torch.where(funded>0.,memory*torch.exp2(-rate*gap),memory)
    return fresco.apply(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,1)


if triton is not None:
    _SPEED = tl.constexpr(_REFRESH)

    @triton.jit
    def fused(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,VARIANT:tl.constexpr):
        local = tl.sum(tl.abs(g),axis=None)*tl.rsqrt((nr*nc).to(tl.float32))
        funded = tl.minimum(oldmag,local)
        direction = g/tl.where(mag>0.,mag,1.)
        work = tl.maximum(0.,-tl.sum(u*direction,axis=None))
        energy = tl.sum(u*u,axis=None)
        agreement = tl.minimum(1.,work*work/tl.where(energy>0.,energy,1.))
        stable = tl.minimum(mag,oldmag)/(tl.maximum(mag,oldmag)+1.e-7)
        rate = _SPEED*(stable*stable)*agreement
        floor: tl.constexpr = 1.1754943508222875e-38
        gap = tl.maximum(0.,tl.log2(tl.maximum(memory,floor))-tl.log2(tl.maximum(funded,floor))-1.)
        memory = tl.where(funded>0.,memory*tl.exp2(-rate*gap),memory)
        return fresco.fused(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,1)


class Fenestra(Current,Gypsum4):
    """Development crossover: restore drive cautiously behind Current's row protection."""
    @classmethod
    def settings(cls):
        return dict(super().settings(),gap_relaxation='positive log2(memory / (2 * supported force)); '
                    'forecast refresh times squared amplitude match times squared downhill cosine')

    def _rule(self,level,translated):
        if not translated and _AMPLITUDE<=level<_OVERDRIVE:
            return sys.modules[__name__],1
        return super()._rule(level,translated)
