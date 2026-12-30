"""Two clocks for a noisy, decaying forecast.

Nominal shrink is a poor proxy for kinetic activity at moderate decay:
normalized forces can renew an entire field before the spring is old.
Once the energy guard has engaged, charge the larger of nominal motion
and contraction, both on the same capped log-survival clock. Very large
LR requests lose reliability in proportion to the squared excess over the
forecast innovation. This is a shock brake, not an increasing LR map.
"""
from inspect import unwrap
import math

import torch

from . import fluence
from .gypsite import Gypsite
from .rind import Rind


class Shale(Rind):
    _threshold = .05
    _middle = 0

    @classmethod
    def settings(cls):
        return dict(super().settings(),cooling='max of nominal motion and shrink after energy crossover',
                    trust='inverse (1 + squared LR excess)',innovation=cls._threshold,
                    energy_band=fluence.settings(cls._middle),amplitude_trigger=Gypsite._leak)

    def _rule(self,level,translated):
        if not translated and self._leak<=level<Gypsite._leak:
            return fluence,self._middle
        return super()._rule(level,translated)

    @torch.no_grad()
    def step(self,closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        highest = largest = peak = 0.
        for group in self.param_groups:
            lr = group['lr']
            s = lr*group['weight_decay']
            highest,largest = max(highest,s),max(largest,lr)
            if group['peak_pull']<Gypsite._leak<=s:
                self._cohorts = None
            if s and any(p.grad is not None for p in group['params']):
                pressure = max(lr,s) if max(s,group['peak_pull'])>=self._leak else s
                exposure = group.get('exposure',0.)-math.log1p(-min(self._limit,pressure))
                group['exposure'] = exposure
                peak = max(peak,exposure)
        cooling = (self._horizon/peak)**self._slope if peak>self._horizon else 1.
        excess = max(0.,largest/self._threshold-1.)
        # Gypsite has already budgeted the contraction; apply only the extra
        # reduction required by the more conservative of the two limits.
        self._cool = cooling*min(1.,max(1.,highest/self._limit)/(1.+excess*excess))
        unwrap(Gypsite.step)(self)
        return loss


class ShaleFull(Shale):
    _middle = 2


class ShaleFast(ShaleFull):
    _slope = 4.


class ShaleShort(ShaleFull):
    _horizon = -math.log(.1)
