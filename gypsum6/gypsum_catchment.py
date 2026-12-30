"""Protect poorly resolved travel on *both* sides of the exploration bill.

The proposal regularizes the tile norm with 1e-7. For a relative attenuation
budget b, its additive term may be neglected only once the signal exceeds
1e-7/b. Charge the square of the supported fraction to both clocks, leaving
resolved motion unchanged. A paid peak remains a separate, independent veto.
"""
import sys

import torch

from .aquila import tl, triton
from . import fluence
from . import fresco
from .gypsum2 import _AMPLITUDE, _OVERDRIVE, _REFRESH
from .sill import Sill

_SCALES = (_REFRESH/1.e-7,_REFRESH**2/1.e-7)


def apply(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,variant):
    previous = torch.where((oldmag==0.) & (memory==0.),mag,oldmag)
    power = (torch.minimum(previous,mag)*_SCALES[variant]).clamp_max(1.).square()
    return fresco.apply(w,g,u*power,oldmag,mag,memory,nr,nc,lr,shrink*power,1)


if triton is not None:
    _TABLE = tl.constexpr(_SCALES)

    @triton.jit
    def fused(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,VARIANT:tl.constexpr):
        scale: tl.constexpr = _TABLE[VARIANT]
        previous = tl.where((oldmag==0.) & (memory==0.),mag,oldmag)
        support = tl.minimum(1.,tl.minimum(previous,mag)*scale)
        power = support*support
        return fresco.fused(w,g,u*power,oldmag,mag,memory,nr,nc,lr,shrink*power,1)


class Catchment(Sill):
    _scale = 0

    @classmethod
    def settings(cls):
        return dict(super().settings(),both_phase_resolution=1./_SCALES[cls._scale],
                    resolution_price='quadratic confirmed support on drive, spring and initial payment')

    def _rule(self,level,translated):
        if not translated and _AMPLITUDE<=level<_OVERDRIVE:
            return sys.modules[__name__],self._scale
        return super()._rule(level,translated)


class Sluice(Catchment):
    _scale = 1


class Strandline(Sill):
    """Relative, scale-free control: remove the unprotected phase entirely."""
    @classmethod
    def settings(cls):
        return dict(super().settings(),deferred_guard=fluence.settings(0))

    def _rule(self,level,translated):
        if not translated and _AMPLITUDE<=level<_OVERDRIVE:
            return fluence,0
        return super()._rule(level,translated)

    def _cross(self,group,previous,shrink):
        # The energy and amplitude bands now share a positive envelope. No
        # balance is negative and no price crossing can invalidate that peak.
        if _AMPLITUDE<=shrink<_OVERDRIVE and previous<_AMPLITUDE:
            self._cohorts = None
            group['peak_pull'] = shrink
        else:
            super()._cross(group,previous,shrink)
