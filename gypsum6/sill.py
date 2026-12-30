"""Gypsum 3 with a step-wide admission check before any irreversible work."""
import math

import torch

from .gypsum3 import Gypsum3


class Sill(Gypsum3):
    """Do not latch guards, charge exposure or dispatch a partial invalid batch."""

    def _clock(self):
        # The closure has already run. Check metadata only, not gradient values:
        # a device reduction or synchronization here would defeat fused updates.
        for group in self.param_groups:
            lr,decay = group['lr'],group['weight_decay']
            if lr<0. or decay<0. or not math.isfinite(lr*decay) or not math.isfinite(lr*lr):
                raise ValueError('invalid learning rate or weight decay')
            if not group.get('unit_priced'):
                for p in group['params']:
                    if p.layout!=torch.strided or not p.is_floating_point():
                        raise RuntimeError('Gypsum requires dense real parameters')
            for p in group['params']:
                g = p.grad
                if g is not None and g.layout!=torch.strided:
                    raise RuntimeError('Gypsum requires dense gradients')
        return super()._clock()
