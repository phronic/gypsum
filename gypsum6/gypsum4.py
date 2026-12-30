"""Gypsum 4: dense PyTorch optimizer with a fused Triton update.

    from gypsum4 import Gypsum4
    opt = Gypsum4(model.parameters(), lr=0.009, weight_decay=0.01)

Use ordinary optimizer parameter groups for different rates or exclusions.
Rates are read on the host. Dense real gradients only; not graph capturable.
"""
from .gypsum_creep import Clast
from .gypsum_relevel import Icefall
from .gypsum_sluice import Sluice
from .loess import Loess

__all__ = ['Gypsum4']


class Gypsum4(Loess, Icefall, Sluice, Clast):
    """Let a high-contraction tile explore before binding its local force peak.

    Translated matrices take precedence over Clast's centered-matrix rule.
    Icefall partitions shifted strips after Sluice identifies unanchored
    pairs. These corrections reuse the existing state, not a second pass.
    """

    @classmethod
    def settings(cls):
        return dict(super().settings(),overdrive_intervention=Clast.__name__)
