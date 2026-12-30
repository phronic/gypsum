"""Reallocate a finite amount of joint travel instead of adding a late clock.

In the continuous exposure variable q, c(q)=min(1,(H/q)^2) integrates to
2H. Call its normalized cumulative integral f. Replacing c by c * T'(f)
keeps this integral when T(0)=0 and T(1)=1. This is conservation of the
clock with fixed prices, not of the realized displacement under changing
forces, schedules, or group membership. The raw exposure still advances.
"""
from .bedding import _YIELD
from .gypsum2 import _HORIZON
from .gypsum_fenestra import Fenestra
from .gypsum_reserve import _overlap


def _fraction(exposure):
    if exposure<=_HORIZON:
        return .5*exposure/_HORIZON
    return 1.-.5*_HORIZON/exposure


class Tide(Fenestra):
    """Multiply early-to-late odds of motion by up to two."""
    _transport = '(1+b) f / (1+b f)'

    @classmethod
    def settings(cls):
        return dict(super().settings(),charge_transport=cls._transport,
                    share='minimum active spring overlap, capped by forecast headroom')

    @staticmethod
    def _density(f,b):
        return (1.+b)/(1.+b*f)**2

    def _clock(self):
        clock = super()._clock()
        if not clock:
            return clock
        exposure,b = 0.,1.
        for group in self.param_groups:
            if len(self.param_groups)>1 and not any(p.grad is not None and p.numel() for p in group['params']):
                continue
            share = _overlap(group)
            if not share:
                # In particular standard low-decay language modeling and
                # mixed active regimes must never fund a faster clock.
                return clock
            b = min(b,share,_YIELD/group['peak_pull']-1.)
            exposure = max(exposure,group.get('exposure',0.))
        return clock*self._density(_fraction(exposure),b)


class Surge(Tide):
    """Take the earlier of two independent travel opportunities."""
    _transport = 'f + b f (1 - f)'

    @staticmethod
    def _density(f,b):
        return 1.+b*(1.-2.*f)


class Shoal(Tide):
    """Move the late fraction forward only after evidence has accumulated."""
    _transport = 'f + b f^2 (1 - f)'

    @staticmethod
    def _density(f,b):
        return 1.+b*f*(2.-3.*f)
