"""Gypsum 6: dense PyTorch optimizer with a fused Triton update.

    from gypsum6 import Gypsum6
    opt = Gypsum6(model.parameters(), lr=0.009, weight_decay=0.01)

Use ordinary optimizer parameter groups for different rates or exclusions.
Rates are read on the host. Dense real gradients only; not graph capturable.
"""
from .gypsum6_nesterov import Gypsum6Nesterov

__all__ = ['Gypsum6']


class Gypsum6(Gypsum6Nesterov):
    """Gypsum 5 with single-pass Nesterov lookahead on low-pressure free 2D tiles.

    On low-pressure free 2D matrices, uses the lookahead motion direction
    (b*m + v)/(1 + b) with stationary odds correction (keep^2) in registers,
    adding zero extra state, HBM passes, or syncs while preserving Gypsum 5's
    exact moderate/high-pressure grokking and adversarial stress behavior.
    """
