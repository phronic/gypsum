"""One dispatch plan for the paired, direct and ordinary Gypsum kernels.

Only static layout decisions are cached. Dispatch is in original cohort
order, including around aliasing parameters, with current gradients, prices,
stream and owners. Cold compilation occurs in the first charged update.
"""
from concurrent.futures import ThreadPoolExecutor
import math

import torch

from . import aquila as a
from . import calcine
from .gypsite import Gypsite
from .lamina import _free_batch
from . import tandem


def _lower(cohorts):
    targets = {}
    for kernel,args in calcine._targets(cohorts):
        if kernel is a._kernel and args[2]=='paired':
            kernel = tandem._kernel
            args = args[0],args[1],args[3]
        targets[kernel,args] = None
    if len(targets)<2:
        return
    with torch.cuda.device(next(iter(targets))[1][0]):
        a.triton.runtime.driver.active.get_current_target()
    with ThreadPoolExecutor(max_workers=min(len(targets),3)) as pool:
        for job in [pool.submit(calcine._prepare,key) for key in targets]:
            job.result()


def _routes(cohorts):
    routes = []
    ordinary = []
    for cohort in cohorts:
        group,dtype,mode,n,d,_,_,members = cohort
        if mode not in ('unit','free') or dtype not in (torch.float32,torch.float16,torch.bfloat16):
            ordinary.append(cohort)
            continue
        if ordinary:
            routes.append(('ordinary',ordinary))
            ordinary = []
        if mode=='free':
            grid = (n+15)//16,(d+63)//64
            routes.append((mode,(group,dtype,n,d,math.sqrt(d),grid,members)))
        else:
            pairs = []
            it = iter(members)
            for p,st,q in it:
                pairs.append((p,st,q,next(it)[1] if q is not None else None))
            routes.append((mode,(group,dtype,n,d,pairs)))
    if routes and ordinary:
        routes.append(('ordinary',ordinary))
    return routes


class Vitreous(tandem.Tandem):
    """Coalesce paths without modifying any Gypsite update equations."""

    @classmethod
    def settings(cls):
        return dict(super().settings(),dispatch='direct free packets + disjoint joint reads',
                    lowering='up to 3 concurrent builds inside the first live step')

    def _build(self,restore=False):
        # Replace Tandem's two-way router, not its pair kernel. Both routes
        # use the same canonical cohort construction and checkpoint checks.
        Gypsite._build(self,restore)
        self._runs = {d:_routes(c) for d,c in self._cohorts.items() if d.type=='cuda' and a.triton is not None}
        if not restore and self._runs and not getattr(self,'_prepared',False):
            _lower(self._cohorts)
            self._prepared = True

    def _batch(self,device,stream,clock):
        routes = self._runs.get(device)
        if not routes or stream is None:
            return Gypsite._batch(self,device,stream,clock)
        cohorts = self._cohorts[device]
        try:
            for kind,plan in routes:
                if kind=='free':
                    _free_batch(device,stream,clock,*plan)
                elif kind=='unit':
                    self._unit_batch(stream,clock,*plan)
                else:
                    self._cohorts[device] = plan
                    Gypsite._batch(self,device,stream,clock)
        finally:
            self._cohorts[device] = cohorts
