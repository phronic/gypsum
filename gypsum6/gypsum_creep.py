"""Controlled release of motion when global cooling and local force collapse coincide.

Three disjoint interventions: a weak-force response, a pressure-driven decay
of the local peak, and an initial half-life of free motion. One state scalar
per tile remains the existing envelope, not an additional statistic.
"""
import sys

import torch

from .aquila import tl, triton
from . import fresco
from .gypsum2 import _AMPLITUDE, _ENERGY, _OVERDRIVE, _REFRESH
from .sill import Sill


def apply(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,variant):
    local = g.abs().sum((-2,-1),True)*(nr*nc).rsqrt()
    funded = torch.minimum(oldmag,local)
    retention = 2047/2048 if variant==0 else min(2047/2048,1.-shrink)
    peak = torch.maximum(funded,torch.where(mag>0,memory*retention,memory))
    q = (funded/torch.where(peak>0,.5*peak,1.)).clamp_max(1.)
    # Below one refresh, one of two coincident observations can be
    # borrowed. The other must still be paid; exact silence earns nothing.
    power = q*q.clamp_min(_REFRESH) if variant==0 else q.square()
    power = torch.where(peak>0,power,(mag>0).to(g.dtype))
    return (1.-shrink*power)*w + power*u,peak


if triton is not None:
    @triton.jit
    def fused(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,VARIANT:tl.constexpr):
        local = tl.sum(tl.abs(g),axis=None)*tl.rsqrt((nr*nc).to(tl.float32))
        funded = tl.minimum(oldmag,local)
        if VARIANT==0:
            retention = 2047./2048.
        else:
            retention = tl.minimum(2047./2048.,1.-shrink)
        peak = tl.maximum(funded,tl.where(mag>0.,memory*retention,memory))
        q = tl.minimum(1.,funded/tl.where(peak>0.,.5*peak,1.))
        if VARIANT==0:
            power = q*tl.maximum(q,.05)
        else:
            power = q*q
        power = tl.where(peak>0.,power,(mag>0.).to(tl.float32))
        return (1.-shrink*power)*w + power*u,peak


class _Immediate(Sill):
    @classmethod
    def settings(cls):
        return dict(super().settings(),overdrive_intervention=cls.__name__)

    def _rule(self,level,translated):
        if not translated and level>=_OVERDRIVE:
            return self._overdrive
        return super()._rule(level,translated)


class Creep(_Immediate):
    """Below the innovation rate, replace one factor of the squared response."""
    _overdrive = sys.modules[__name__],0


class Vein(_Immediate):
    """During activity let old evidence erode at least as fast as the spring."""
    _overdrive = sys.modules[__name__],1


class Clast(_Immediate):
    """Buy half a contraction lifetime of exploration before latching a force peak."""
    _overdrive = fresco,4

    def _cross(self,group,previous,shrink):
        if _ENERGY<=previous<_AMPLITUDE and shrink>=_OVERDRIVE:
            # A schedule can skip the deferred band in one jump. Clear the old
            # energy envelope, which is not itself a paid exploration balance.
            for p in group['params']:
                st = self.state.get(p)
                if st and 'particles' in st and not st['translated']:
                    st['particles'][...,2].zero_()
        super()._cross(group,previous,shrink)
