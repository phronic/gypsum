"""Return part of an exploration payment when group and tile both brake.

The deferred force guard pays exploration out of realized local motion.
The full group clock also charges the same period. If the spring contributes
more than one refresh of squared motion, the overlap can be substantial.
Only relax the shared clock after its natural horizon. The base clock still
owns all state, admission, shock projection and inactive-group handling.
"""
from .fresco import _BILLS
from .gypsum2 import _AMPLITUDE, _HORIZON, _OVERDRIVE, _REFRESH
from .sill import Sill

_REFUND = .5*_BILLS[1]


def _overlap(group):
    if not _AMPLITUDE<=group['peak_pull']<_OVERDRIVE:
        return 0.
    energy = min(1.,group['weight_decay'])**2
    return max(0.,(energy-_REFRESH)/(1.-_REFRESH))


class Spur(Sill):
    """Let a second independent channel use the rejected fraction of motion."""
    _reserve = 'two independent opportunities'

    @classmethod
    def settings(cls):
        return dict(super().settings(),deferred_reserve=cls._reserve,
                    overlap='spring energy above refresh, normalized to unit contraction')

    @staticmethod
    def _rebate(exposure):
        # 1 - (1-c)^2 relative to c. Finite total motion; at most twice c.
        return 1.-(_HORIZON/exposure)**2

    def _clock(self):
        clock = super()._clock()
        if clock is None or clock>=1.:
            return clock
        # Only the active owner of the maximum charge may refund it. With
        # equal exposures honor the more restrictive of the two clocks.
        peak = _HORIZON
        share = 0.
        for group in self.param_groups:
            exposure = group.get('exposure',0.)
            if exposure<=_HORIZON or exposure<peak or not any(
                    p.grad is not None and p.numel() for p in group['params']):
                continue
            contribution = _overlap(group)
            share = min(share,contribution) if peak==exposure else contribution
            peak = exposure
        return clock*(1.+share*self._rebate(peak)) if share else clock


class Lagoon(Spur):
    """Refund the mean paid dose of a uniformly filled exploration reserve."""
    _reserve = 'one-time average exploration repayment'

    @staticmethod
    def _rebate(exposure):
        # The deferred guard's activation bill is log(10). The shadow dose
        # is never less than the horizon, so projection cannot exceed unity.
        shadow = max(_HORIZON,exposure-_REFUND)
        return (exposure/shadow)**2-1.
