"""Cool the forecast as its starting coordinates lose their influence.

Absent drive, the residual scale of the initial weights is prod(1-s),
s = nominal fractional contraction. Charge -log(1-s) to the envelope of
this counterfactual spring, even when local work later suppresses decay.
Only after its surviving fraction falls below the forecast innovation do
we cut the global step. The clock needs no iteration count or loss signal.
"""
from inspect import unwrap
import math

import torch

from .calcine import Calcine
from .gypsite import Gypsite
from . import mortar
from . import stucco


class Patina(Calcine,Gypsite):
    _limit = 4.*.05**2
    _horizon = -math.log(.05)
    _slope = 1.

    @classmethod
    def settings(cls):
        return dict(super().settings(), cooling='max accumulated negative log of nominal survival',
                    horizon=cls._horizon, cooling_exponent=cls._slope)

    def _batch(self,device,stream,clock):
        super()._batch(device,stream,clock*self._cool)

    @torch.no_grad()
    def step(self,closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        peak = 0.
        for group in self.param_groups:
            s = group['lr']*group['weight_decay']
            if s and any(p.grad is not None for p in group['params']):
                exposure = group.get('exposure',0.)-math.log1p(-min(self._limit,s))
                group['exposure'] = exposure
                peak = max(peak,exposure)
        self._cool = (self._horizon/peak)**self._slope if peak>self._horizon else 1.
        unwrap(Gypsite.step)(self)
        return loss


class PatinaSteep(Patina):
    _slope = 2.


class PatinaSoft(Patina):
    _slope = .5


class PatinaEarly(Patina):
    _horizon = -math.log(.2)


class PatinaFine(Patina):
    _limit = 2.*.05**2


class PatinaLane(Patina):
    _force = mortar


class PatinaPull(Patina):
    _force = stucco
    _variant = 1
