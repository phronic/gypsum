"""Charge a contraction only after projecting it into the forecast's trust interval."""
import math

from .gypsum2 import Gypsum2, _ENERGY, _HORIZON, _REFRESH


# A retained forecast is typically 1/refresh observations old. In that
# lifetime, let pure decay replace at most one momentum innovation.
_YIELD = -math.expm1(_REFRESH*math.log1p(-.1))


class Bedding(Gypsum2):
    @classmethod
    def settings(cls):
        return dict(super().settings(),contraction_limit=_YIELD,
                    cooling='exposure uses motion after local spring saturation, before shared cooling')

    def _clock(self):
        highest = largest = exposure = 0.
        active = False
        for group in self.param_groups:
            if not any(p.grad is not None and p.numel() for p in group['params']):
                continue
            active = True
            lr = group['lr']
            shrink = lr*group['weight_decay']
            highest = max(highest,shrink)
            largest = max(largest,lr)
            previous = group['peak_pull']
            if shrink>previous:
                self._cross(group,previous,shrink)
            total = group.get('exposure',0.)
            if shrink:
                pressure = max(lr,shrink) if group['peak_pull']>=_ENERGY else shrink
                if shrink>_YIELD:
                    pressure *= _YIELD/shrink
                total -= math.log1p(-min(self._limit,pressure))
                group['exposure'] = total
            exposure = max(total,exposure)
        if not active:
            return None
        cooling = (_HORIZON/exposure)**2 if exposure>_HORIZON else 1.
        excess = max(0.,largest/_REFRESH-1.)
        return cooling/max(1.+excess*excess,highest/_YIELD)
