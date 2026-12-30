"""Gypsum 2: dense PyTorch optimizer with single-pass Triton updates.

    from gypsum2 import Gypsum2
    opt = Gypsum2(model.parameters(), lr=.009, weight_decay=.01)

Schedule the usual parameter-group fields. Pass the peak LR at construction
when using a warmup. Preserve parameter order and group boundaries on resume.
An active group's decay pressure can brake every active group's motion; use
separate optimizer instances if independent clocks are needed. Rates above
the forecast refresh rate invoke a nonmonotone impulse brake.
"""
from collections import defaultdict
import math

import torch

from . import aquila as a
from . import fluence
from . import fresco
from . import grain
from . import gypsum_strips
from .gypsite import Gypsite, _check_state
from .lamina import _free_batch
from .tandem import Tandem
from .vitreous import _lower, _routes

__all__ = ['Gypsum2']

_REFRESH = .05
_HORIZON = -math.log(_REFRESH)
_RETENTION = (1.-_REFRESH)**2
_AMPLITUDE = Gypsite._leak
# Solve 1-(1-s)^2 = envelope leakage for the pressure on energy.
_ENERGY = _AMPLITUDE/(1.+math.sqrt(1.-_AMPLITUDE))
_OVERDRIVE = _REFRESH*.1


def _moments(p):
    if p.dtype in (torch.float32,torch.float64):
        return torch.stack(torch.std_mean(p,correction=0))
    # Do not round two close statistics to the storage dtype, or allocate
    # an upcast copy of a potentially very large matrix.
    mean = p.mean(dtype=torch.float64)
    ms = torch.linalg.vector_norm(p,dtype=torch.float64).square()/p.numel()
    return torch.stack(((ms-mean.square()).clamp_min_(0.).sqrt_(),mean))


def _prepare(group,state):
    params = group['params']
    a._price_units(params,state)
    devices = defaultdict(list)
    for p in params:
        if not p.is_floating_point():
            raise RuntimeError('Gypsum2 requires dense real parameters')
        if p.numel() and 'unit' not in state[p]:
            devices[p.device].append(p)
    for fields in devices.values():
        matrices = [p for p in fields if a._layout(p)[2]]
        if matrices:
            a._price_group(matrices,state)
        moments = torch.stack([_moments(p) for p in fields]).tolist()
        for p,(std,mean) in zip(fields,moments):
            st = state[p]
            if 'gain' in st:
                st['translated'] = abs(mean)>std*min(1.,8./math.sqrt(p.numel()))
                if st['translated']:
                    share = min(1.,abs(mean)/std)**2 if std else 1.
                    st['gain'] = st['gain']/(1.-_RETENTION*(1.-share*share))
            else:
                ac = std/math.hypot(std,mean) if std else 0.
                cap = _REFRESH*std*math.sqrt((1.+ac*ac)/(2.-ac*ac))
                st['credit'] = (1.+19.*ac,cap)


def _validate(group,state,rule):
    for p in group['params']:
        if not p.numel():
            continue
        st = state.get(p,{})
        if not group.get('unit_priced'):
            if st:
                raise ValueError('unpriced group has optimizer state')
            continue
        n,d,matrix = a._layout(p)
        if matrix:
            mode = 'guard' if rule(group['peak_pull'],st['translated'])[0] else 'free'
        else:
            mode = 'unit' if 'unit' in st else 'vector' if n==1 else 'edge'
            if mode!='unit' and 'credit' not in st:
                raise ValueError('missing strip credit')
        _check_state(p,st,n,d,mode)


def _actions(cohorts,native):
    """Keep parameter order. Only runs of compatible ordinary kernels coalesce."""
    block = []
    for c in cohorts:
        if c[2] in ('edge','vector') and any(st['credit'][1]>0. for _,st in c[-1]):
            if block:
                yield from (_routes(block) if native else []) or [('ordinary',block)]
                block = []
            yield 'strip',c
        else:
            block.append(c)
    if block:
        yield from (_routes(block) if native else []) or [('ordinary',block)]


class Gypsum2(Tandem):
    """Gypsum with a local force gate and a bounded group motion clock."""
    _limit = 4.*_REFRESH**2
    _leak = _ENERGY
    _force = fresco
    _variant = 1

    def __init__(self,params,lr=.009,weight_decay=.01):
        super().__init__(params,lr=lr,weight_decay=weight_decay)

    @classmethod
    def settings(cls):
        return dict(super().settings(),translation='|mean| > min(std, 8 standard errors)',
                    centered_rule=grain.settings(0),energy_band=fluence.settings(2),
                    amplitude_trigger=_AMPLITUDE,immediate_trigger=_OVERDRIVE,
                    immediate=fluence.settings(0),forecast_refresh=_REFRESH,
                    cooling='quadratic inverse cumulative log erosion; zero decay retains prior exposure',
                    horizon=_HORIZON,shock='inverse (1 + squared LR excess)',
                    translated_gain='inverse residual survival charged by squared DC share',
                    reserve_retention=_RETENTION,strip_credit='1 + 19 * AC/RMS; vectors only without decay',
                    strip_refresh='0.05 std times sqrt((1+AC energy fraction)/(2-AC energy fraction))',
                    strip_erosion='capped at half the nominal downhill displacement',
                    lowering='three parallel cold builds; paid strip packets by live rate and age')

    def _rule(self,level,translated):
        if translated:
            return grain,0
        if level<_ENERGY:
            return None,0
        if level<_AMPLITUDE:
            return fluence,2
        if level>=_OVERDRIVE:
            return fluence,0
        return fresco,1

    def _build(self,restore=False):
        if restore:
            # An untouched group has no prices yet. Its model weights may
            # themselves only be restored after optimizer.load_state_dict.
            self._program = {}
            for group in self.param_groups:
                _validate(group,self.state,self._rule)
            return
        for group in self.param_groups:
            if not group.get('unit_priced'):
                _prepare(group,self.state)
                group.update(unit_priced=True,guard_policy=self.settings())
        Gypsite._build(self)
        self._program = {}
        lower = {}
        for dev,cohorts in self._cohorts.items():
            native = dev.type=='cuda' and a.triton is not None
            self._program[dev] = tuple(_actions(cohorts,native))
            if native and not getattr(self,'_prepared',False):
                lower[dev] = [c for c in cohorts if c[2]!='edge' or not any(st['credit'][1]>0. for _,st in c[-1])]
        if lower:
            _lower(lower)
            self._prepared = True

    def _cross(self,group,previous,shrink):
        if (previous<_ENERGY<=shrink or previous<_AMPLITUDE<=shrink or previous<_OVERDRIVE<=shrink):
            self._cohorts = None
        if _ENERGY<=previous<_AMPLITUDE<=shrink<_OVERDRIVE:
            # A positive force envelope must never count as payment of the
            # exploration bill. Translated tiles never change coordinates.
            for p in group['params']:
                st = self.state.get(p)
                if st and 'particles' in st and not st['translated']:
                    st['particles'][...,2].zero_()
        group['peak_pull'] = shrink

    def _clock(self):
        highest = largest = exposure = 0.
        active = False
        for group in self.param_groups:
            if not any(p.grad is not None and p.numel() for p in group['params']):
                continue
            active = True
            lr = group['lr']
            shrink = lr*group['weight_decay']
            largest = max(largest,lr)
            highest = max(highest,shrink)
            previous = group['peak_pull']
            if shrink>previous:
                self._cross(group,previous,shrink)
            total = group.get('exposure',0.)
            if shrink:
                pressure = max(lr,shrink) if group['peak_pull']>=_ENERGY else shrink
                total -= math.log1p(-min(self._limit,pressure))
                group['exposure'] = total
            exposure = max(exposure,total)
        if not active:
            return None
        cooling = (_HORIZON/exposure)**2 if exposure>_HORIZON else 1.
        excess = max(0.,largest/_REFRESH-1.)
        return cooling/max(1.+excess*excess,highest/self._limit)

    def _batch(self,device,stream,clock):
        cohorts = self._cohorts[device]
        try:
            for kind,plan in self._program[device]:
                if kind=='free':
                    _free_batch(device,stream,clock,*plan)
                elif kind=='unit':
                    self._unit_batch(stream,clock,*plan)
                elif kind=='strip':
                    gypsum_strips.run(device,stream,clock,plan)
                else:
                    self._cohorts[device] = plan
                    Gypsite._batch(self,device,stream,clock)
        finally:
            self._cohorts[device] = cohorts

    @torch.no_grad()
    def step(self,closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        clock = self._clock()
        if clock is None:
            return loss
        if self._cohorts is None:
            self._build()
        for device in self._cohorts:
            if device.type=='cuda' and a.triton is not None:
                with torch.cuda.device(device):
                    self._batch(device,torch.cuda.current_stream(device),clock)
            else:
                self._batch(device,None,clock)
        return loss
