"""Gypsum 3: dense PyTorch optimizer, fused on supported Triton devices.

    from gypsum3 import Gypsum3
    opt = Gypsum3(model.parameters(), lr=0.009, weight_decay=0.01)

Use ordinary optimizer parameter groups for exclusions or width-scaled rates.
Like Gypsum 2, this is not graph-capturable: schedules are read on the host.
"""
import math

from .bedding import _YIELD
from .facies import Facies
from .gypsum2 import _AMPLITUDE, _ENERGY, _HORIZON, _OVERDRIVE, _REFRESH

__all__ = ['Gypsum3']


class Gypsum3(Facies):
    """Couple the fused local force guard to a bounded contraction clock.

    Peak contraction selects a persistent local guard. Current contraction
    limits the entire displacement, not decay alone: the drive and spring
    must keep their ratio. No model, data, loss or step horizon is needed.
    """
    @classmethod
    def settings(cls):
        return dict(super().settings(),contraction_limit=_YIELD,
                    cooling='quadratic inverse log erosion after local saturation; '
                    'deferred groups pay the logarithmic mean; inactive groups do not age')

    def _clock(self):
        largest = highest = exposure = 0.
        active = False
        for group in self.param_groups:
            if not any(p.grad is not None and p.numel() for p in group['params']):
                continue
            active = True
            lr,decay = group['lr'],group['weight_decay']
            shrink = lr*decay
            largest = max(largest,lr)
            highest = max(highest,shrink)
            peak = group['peak_pull']
            if shrink>peak:
                self._cross(group,peak,shrink)
                peak = shrink
            total = group.get('exposure',0.)
            if shrink:
                pressure = max(lr,shrink) if peak>=_ENERGY else shrink
                if _AMPLITUDE<=peak<_OVERDRIVE and decay<1.:
                    pressure = self._deferred(lr,decay,shrink,total)
                # Rejected demand must not count as delivered erosion.
                # Limit one forecast lifetime to one momentum innovation.
                if shrink>_YIELD:
                    pressure *= _YIELD/shrink
                total -= math.log1p(-min(self._limit,pressure))
                group['exposure'] = total
            exposure = max(exposure,total)
        if not active:
            return None
        cooling = (_HORIZON/exposure)**2 if exposure>_HORIZON else 1.
        excess = max(0.,largest/_REFRESH-1.)
        return cooling/max(1.+excess*excess,highest/_YIELD)
