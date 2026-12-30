"""Different clocks for motion and shrinkage after flow collapses.

Confirmed force fraction x buys x² of the velocity budget. Paying x rather
than x² of the spring lets a tile still unwind a spurious high-margin fit
without applying a full normalized step to ever smaller gradients.
"""
import sys

import torch
from .aquila import tl, triton
from .gypsite import Gypsite


def settings(v):
    return dict(signal='confirmed mean absolute force', retention=2047/2048,
                aperture=(.5 if v==1 else 1. if v==2 else .75),
                drive_exponent=2, spring=('sqrt' if v==3 else 'quadratic' if v==4 else 'linear'))


def apply(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,variant):
    confirmed = torch.minimum(oldmag,g.abs().sum((-2,-1),True)*(nr*nc).rsqrt())
    envelope = torch.maximum(confirmed,torch.where(mag>0,memory*(2047/2048),memory))
    goal = settings(variant)['aperture']*envelope
    x = torch.where(goal>0,(confirmed/torch.where(goal>0,goal,1.)).clamp_max(1.),(mag>0).to(g.dtype))
    decay = x.sqrt() if variant==3 else x.square() if variant==4 else x
    return (1.-shrink*decay)*w+x.square()*u,envelope


if triton is not None:
    @triton.jit
    def fused(w,g,u,oldmag,mag,memory,nr,nc,lr,shrink,VARIANT:tl.constexpr):
        confirmed = tl.minimum(oldmag,tl.sum(tl.abs(g),axis=None)*tl.rsqrt((nr*nc).to(tl.float32)))
        envelope = tl.maximum(confirmed,tl.where(mag>0.,memory*(2047./2048.),memory))
        if VARIANT==1:
            goal = .5*envelope
        elif VARIANT==2:
            goal = envelope
        else:
            goal = .75*envelope
        x = tl.where(goal>0.,tl.minimum(1.,confirmed/tl.where(goal>0.,goal,1.)),(mag>0.).to(tl.float32))
        if VARIANT==3:
            decay = tl.sqrt(x)
        elif VARIANT==4:
            decay = x*x
        else:
            decay = x
        return (1.-shrink*decay)*w+(x*x)*u,envelope


class Stucco(Gypsite):
    _force = sys.modules[__name__]


class StuccoOpen(Stucco):
    _variant = 1


class StuccoTight(Stucco):
    _variant = 2


class StuccoRoot(Stucco):
    _variant = 3


class StuccoJoint(Stucco):
    _variant = 4
