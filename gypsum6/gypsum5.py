"""Gypsum 5: dense PyTorch optimizer with a fused Triton update.

    from gypsum5 import Gypsum5
    opt = Gypsum5(model.parameters(), lr=0.009, weight_decay=0.01)

Use ordinary optimizer parameter groups for different rates or exclusions.
Rates are read on the host. Dense real gradients only; not graph capturable.
"""
from .gypsum_mill import Mill

__all__ = ['Gypsum5']


class Gypsum5(Mill):
    """Gypsum 4 with continuous squared-energy clock participation across groups.

    Preserves the fast free route at low contraction pressure (e.g. LLM
    pretraining) while smoothly allocating early motion across moderate- and
    high-decay parameter groups without extra state, HBM passes, or syncs.
    """
