"""Compare loss of *energy* to leakage of the confirmed-force envelope.

A nominal decay of s consumes a fraction 1-(1-s)^2 of squared weight.
Guard once this beats the reference's 1/2048 leak. The stable expression
avoids subtracting two almost equal floats. This still leaves small-pull
operators on the exact original two-statistic path.
"""
import math

from .patina import PatinaSteep


class Rind(PatinaSteep):
    _leak = (1./2048) / (1. + math.sqrt(2047./2048))


class RindPeak(Rind):
    """Control: normalize by adjacent L2 instead of the L1 density floor."""
    _variant = 1


class RindFull(Rind):
    """Control: don't spend the full budget until demand regains its peak."""
    _variant = 2
