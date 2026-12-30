"""Bounded first-step parallel lowering for Gypsite shape cohorts.

No work before the optimizer's first update. Do not warm a speculative
shape, issue a dummy launch or keep a pool alive during training. New
signatures (e.g. gradients that were None) lower on demand as usual.
"""
from concurrent.futures import ThreadPoolExecutor

import torch

from . import alabaster as al
from . import aquila as a
from . import gypsum
from .gypsite import Gypsite


def _prepare(item):
    kernel, args = item
    with torch.cuda.device(args[0]):
        kernel(*args)[(1,1,1)]  # materialize the host handle, no device launch


def _targets(cohorts):
    keys = {}
    for dev,plans in cohorts.items():
        if dev.type!='cuda':
            continue
        for _,dtype,mode,_,d,rule,variant,members in plans:
            if dtype not in (torch.float32,torch.float16,torch.bfloat16):
                continue
            used = 0
            align = d*4 if mode in ('free','guard') else d
            for member in members:
                p,st = member[:2]
                g = p.grad
                if g is None or g.layout!=torch.strided or not (p.is_contiguous() and g.is_contiguous()):
                    continue
                if mode=='vector':
                    keys[gypsum._kernel,(dev,dtype)] = None
                    break
                if mode=='unit':
                    peer = member[2]
                    if peer is not None and peer.grad is not None and peer.grad.is_contiguous():
                        aligned = d%8==0 and (p.data_ptr()|g.data_ptr()|peer.grad.data_ptr())%16==0
                        keys[a._kernel,(dev,dtype,'paired',aligned)] = None
                    continue
                align |= p.data_ptr() | g.data_ptr()
                used += 1
                if used==a._PACK:
                    _insert(keys,mode,dev,dtype,rule,variant,align)
                    used = 0
                    align = d*4 if mode in ('free','guard') else d
            if used:
                _insert(keys,mode,dev,dtype,rule,variant,align)
    return keys


def _insert(keys,mode,device,dtype,rule,variant,alignment):
    aligned = alignment%(16 if mode=='edge' else 64)==0
    if mode=='free':
        keys[a._kernel,(device,dtype,'matrix',aligned)] = None
    else:
        keys[al._kernel,(device,dtype,rule,variant,aligned)] = None


class Calcine:
    """Mixin: compile cold entry points in parallel, join before dispatch."""
    @classmethod
    def settings(cls):
        return dict(super().settings(),lowering='up to 3 concurrent builds inside first live step')

    def _build(self,restore=False):
        super()._build(restore)
        if restore or a.triton is None or getattr(self,'_prepared',False):
            return
        keys = _targets(self._cohorts)
        if len(keys)>1:
            with torch.cuda.device(next(iter(keys))[1][0]):
                a.triton.runtime.driver.active.get_current_target()
            with ThreadPoolExecutor(max_workers=min(len(keys),3)) as pool:
                for job in [pool.submit(_prepare,key) for key in keys]:
                    job.result()
        self._prepared = True


class Gesso(Calcine,Gypsite):
    """Same displacement and signatures as Gypsite; different cold-path scheduling."""
