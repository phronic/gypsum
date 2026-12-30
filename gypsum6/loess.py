"""Loess: put translation-sensitive proposals in series with a finite conductance.

On a centered initialization the usual weights provide a reference origin.
Otherwise two renewal uncertainties, one per axis, give a joint budget r².
Use the harmonic mean of the present step and r² instead of spending the full
nominal step. This caps travel at 2r² while preserving positive response to
an increased rate and an exactly inactive step at zero. No additional state.
"""
from . import grain
from .aquila import triton, tl
from .gypsum2 import _REFRESH
from .sill import Sill


class _Series:
    @staticmethod
    def apply(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,variant):
        share = 2./(1.+lr/(_REFRESH*_REFRESH))
        return grain.apply(w,g,u*share,oldmag,mag,memory,nr,nc,lr,shrink*share,variant)

    if triton is not None:
        @staticmethod
        @triton.jit
        def fused(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,VARIANT:tl.constexpr):
            share = 2./(1.+lr/(.05*.05))
            return grain.fused(w,g,u*share,oldmag,mag,memory,nr,nc,lr,shrink*share,VARIANT)


class Loess(Sill):
    """Change only the force budget for matrices that already require centering."""
    @classmethod
    def settings(cls):
        return dict(super().settings(),translated_motion='harmonic mean of live rate and squared refresh')

    def _rule(self,level,translated):
        return (_Series,0) if translated else super()._rule(level,translated)
