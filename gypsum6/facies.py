"""Charge uncertain contraction only in the deferred exploration regime."""
import math

from .gypsum2 import Gypsum2, _AMPLITUDE, _ENERGY, _HORIZON, _OVERDRIVE, _REFRESH


class Facies(Gypsum2):
    """Log-average the two prices only when tiles can be at different phases."""
    @classmethod
    def settings(cls):
        return dict(super().settings(),deferred_price='logarithmic mean of shrink and full motion; '
                    'do not give this discount to force-guarded regimes')

    @staticmethod
    def _deferred(lr,decay,shrink,exposure):
        # The unfunded and protected tiles in a group coexist. Average the
        # price lr * decay**u over every possible log-scale mix u in [0,1].
        return lr*((1.-decay)/-math.log(decay))

    def _clock(self):
        highest = largest = exposure = 0.
        active = False
        for group in self.param_groups:
            if not any(p.grad is not None and p.numel() for p in group['params']):
                continue
            active = True
            lr,decay = group['lr'],group['weight_decay']
            shrink = lr*decay
            largest = max(largest,lr)
            highest = max(highest,shrink)
            previous = group['peak_pull']
            if shrink>previous:
                self._cross(group,previous,shrink)
            total = group.get('exposure',0.)
            if shrink:
                peak = group['peak_pull']
                pressure = max(lr,shrink) if peak>=_ENERGY else shrink
                if _AMPLITUDE<=peak<_OVERDRIVE and decay<1.:
                    pressure = self._deferred(lr,decay,shrink,total)
                total -= math.log1p(-min(self._limit,pressure))
                group['exposure'] = total
            exposure = max(total,exposure)
        if not active:
            return None
        cooling = (_HORIZON/exposure)**2 if exposure>_HORIZON else 1.
        excess = max(0.,largest/_REFRESH-1.)
        return cooling/max(1.+excess*excess,highest/self._limit)
