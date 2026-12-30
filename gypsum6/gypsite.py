"""Gypsum with a bounded contraction clock and cached shape cohorts.

    from gypsite import Gypsite
    opt = Gypsite(model.parameters(), lr=.009, weight_decay=.01)

Use a force envelope when the per-step contraction s=lr*decay reaches
its leakage rate q: below that crossover, the reference forgets the
peak faster than the spring erodes a fitted weight. Latch protection
at the largest contraction requested (including the initial group price).
With a large DC offset the origin is a poor reference even at very small s;
charge only differential decay in that case, funded by downhill travel.

Cohorts keep tensor references, never persistent addresses or gradient
references. A new gradient, a lagging parameter, or a new CUDA stream is
resolved on each step. Preserve parameter order and groups on resume.
"""
from collections import defaultdict
import math

import torch

from . import alabaster as al
from . import aquila as a
from . import fluence
from . import gypsum
from . import plinth
from . import travertine
from .warbler import _radius


def _initial_scale(params, state):
    # One small transfer per device and group. Avoid a per-tensor host wait,
    # and don't allocate a shadow copy of any matrix on device.
    moments = torch.stack([torch.stack(torch.std_mean(p, correction=0)) for p in params]).tolist()
    for p,(spread,mean) in zip(params,moments):
        state[p]['translated'] = abs(mean)>spread


def _init(p, st, n, d, mode):
    m = st['m'] = torch.zeros_like(p,dtype=a._dtype(p),memory_format=torch.contiguous_format)
    if mode in ('free','guard'):
        st['particles'] = m.new_zeros((n+15)//16,(d+63)//64,2 if mode=='free' else 3)
    else:
        st.update(age=0,rms=m.new_zeros(n,(d+127)//128))


def _matrix_launch(device,dtype,stream,n,d,lr,decay,keep,entries,rule,variant):
    grid = ((n+15)//16,(d+63)//64)
    rho = a._stationary(keep)
    for j in range(0,len(entries),a._PACK):
        batch = entries[j:j+a._PACK]
        packet,aligned = a._packet(batch,d,stream,True)
        if rule is None:
            kernel = a._kernel(device,dtype,'matrix',aligned)
            kernel[(*grid,len(batch))](packet,n,d,.2*lr,decay,keep,rho,None,aligned,stream=stream.cuda_stream)
        else:
            kernel = al._kernel(device,dtype,rule,variant,aligned)
            kernel[(*grid,len(batch))](packet,n,d,lr,decay,keep,rho,None,None,variant,aligned,stream=stream.cuda_stream)


def _vector_launch(device,dtype,stream,d,rate,decay,corr,fresh,entries):
    kernel = gypsum._kernel(device,dtype)
    for j in range(0,len(entries),a._PACK):
        batch = entries[j:j+a._PACK]
        packet,_ = a._packet(batch,d,stream,False)
        kernel[((d+127)//128,len(batch),1)](packet,d,rate,decay,corr,int(fresh),1.,None,
                                             stream=stream.cuda_stream)


def _dense_gradient(p):
    g = p.grad
    if g is not None and g.layout != torch.strided:
        raise RuntimeError('Gypsite requires dense gradients')
    return g


def _check_state(p,st,n,d,mode):
    sizes = {}
    if mode in ('guard','free'):
        sizes['gain'] = ()
    if mode=='unit':
        sizes['unit'] = ()
    if 'm' in st:
        sizes['m'] = p.shape
        if mode in ('guard','free'):
            sizes['particles'] = ((n+15)//16,(d+63)//64,2 if mode=='free' else 3)
        else:
            sizes['rms'] = (n,(d+127)//128)
            if mode=='vector':
                sizes['anchor'] = ((d+127)//128,)
            if 'survival' in st:
                sizes['survival'] = sizes['rms']
    for name,shape in sizes.items():
        x = st.get(name)
        if (not torch.is_tensor(x) or x.shape!=shape or x.dtype!=a._dtype(p)
                or x.device!=p.device or x.layout!=torch.strided):
            raise ValueError('invalid Gypsite '+name)
        st[name] = x.clone(memory_format=torch.contiguous_format) if x.dtype==p.dtype else x.contiguous()


class Gypsite(gypsum.Gypsum):
    """A dense optimizer. Rates and state are public PyTorch parameter groups."""
    _force = fluence
    _variant = 0
    _limit = 2.*.05**2
    _leak = 1./2048

    @classmethod
    def settings(cls):
        return dict(super().settings(), overdrive=cls._limit, crossover=cls._leak,
                    activation='peak requested shrink including group initial rate',
                    translation='abs(initial mean) > initial std', centered_rule=plinth.settings(0),
                    force_clock=cls._force.settings(cls._variant), force_rule=cls._force.__name__.rsplit('.',1)[-1],
                    unpriced_rows=travertine.settings(0), dispatch='shape cohorts with fresh gradient pointers')

    def add_param_group(self,group):
        super().add_param_group(group)
        g = self.param_groups[-1]
        g['peak_pull'] = g['lr'] * g['weight_decay']
        self._cohorts = None

    def load_state_dict(self, state_dict):
        for group in state_dict['param_groups']:
            if group.get('guard_policy') != self.settings() and (group.get('unit_priced') or 'peak_pull' not in group):
                raise ValueError('incompatible Gypsite state')
        super().load_state_dict(state_dict)
        self._cohorts = None
        self._build(restore=True)

    def _rule(self,level,translated):
        if translated:
            return plinth,0
        if level < self._leak:
            return None,0
        return self._force,self._variant

    def _build(self,restore=False):
        result = defaultdict(list)
        for group in self.param_groups:
            params = group['params']
            if not group.get('unit_priced'):
                a._price_units(params,self.state)
                matrices = defaultdict(list)
                for p in params:
                    if not p.is_floating_point():
                        raise RuntimeError('Gypsite requires real floating-point parameters')
                    if p.numel() and a._layout(p)[2]:
                        matrices[p.device].append(p)
                for cohort in matrices.values():
                    a._price_group(cohort,self.state)
                    _initial_scale(cohort,self.state)
                group.update(unit_priced=True,guard_policy=self.settings())
            shapes,unpaired = defaultdict(list),{}
            for p in params:
                if not p.numel():
                    continue
                n,d,matrix = a._layout(p)
                st = self.state[p]
                rule,variant = None,0
                if matrix:
                    rule,variant = self._rule(group['peak_pull'],st['translated'])
                    mode = 'guard' if rule else 'free'
                    if not restore and rule and 'particles' in st and st['particles'].shape[-1]==2:
                        st['particles'] = torch.nn.functional.pad(st['particles'],(0,1))
                elif n==1:
                    mode = 'vector'
                else:
                    mode = 'unit' if 'unit' in st else 'edge'
                if restore:
                    _check_state(p,st,n,d,mode)
                if mode=='unit':
                    key = (p.device,p.dtype,p.shape)
                    peer = unpaired.pop(key,None)
                    if peer is None:
                        unpaired[key] = p
                    else:
                        shapes[p.device,p.dtype,mode,n,d,rule,variant].extend(((peer,self.state[peer],p),(p,st,peer)))
                else:
                    shapes[p.device,p.dtype,mode,n,d,rule,variant].append((p,st))
            for p in unpaired.values():
                n,d,_ = a._layout(p)
                shapes[p.device,p.dtype,'unit',n,d,None,0].append((p,self.state[p],None))
            for (device,dtype,mode,n,d,rule,variant),members in shapes.items():
                result[device].append((group,dtype,mode,n,d,rule,variant,members))
        self._cohorts = result

    def _batch(self,device,stream,clock):
        for group,dtype,mode,n,d,rule,variant,members in self._cohorts[device]:
            lr = group['lr']*clock
            decay = lr*group['weight_decay']
            if mode=='unit':
                batches = defaultdict(list)
                for p,st,q in members:
                    a._observe(p,_dense_gradient(q) if q is not None else None,st,lr,decay,batches)
                for key,entries in batches.items():
                    a._launch(*key,entries,decay)
                continue
            native = stream is not None and dtype in (torch.float32,torch.float16,torch.bfloat16)
            if mode in ('guard','free'):
                keep = .95/(1.+.2*lr*math.sqrt(d))
                entries = []
                for p,st in members:
                    g = _dense_gradient(p)
                    if g is None:
                        continue
                    if 'm' not in st:
                        _init(p,st,n,d,mode)
                    e = p,g,st['m'],st['particles'],st['gain']
                    if native and p.is_contiguous() and g.is_contiguous():
                        entries.append(e)
                    elif rule is None:
                        a._matrix(*e,n,d,.2*lr,decay,keep)
                    else:
                        al._reference(*e,n,d,lr,decay,keep,rule,variant)
                if entries:
                    _matrix_launch(device,dtype,stream,n,d,lr,decay,keep,entries,rule,variant)
                continue
            buckets = defaultdict(list)
            for p,st in members:
                g = _dense_gradient(p)
                if g is None:
                    continue
                if 'm' not in st:
                    _init(p,st,n,d,mode)
                m,rms = st['m'],st['rms']
                age = st['age'] = st['age']+1
                fused = native and p.is_contiguous() and g.is_contiguous()
                entry = p,g,m,rms
                if mode=='vector':
                    if age==1:
                        st['anchor'] = m.new_empty(rms.numel()) if fused else _radius(p.to(m.dtype),d)
                    entry += (st['anchor'],)
                if fused:
                    buckets[age].append(entry)
                else:
                    rate,corr = lr/(1.-.9**(age+1)),1./(1.-.95**age)
                    if mode=='vector':
                        gypsum._reference(*entry,d,rate,decay,corr,1.)
                    else:
                        travertine.reference(*entry,n,d,rate,decay,corr,0)
            for age,entries in buckets.items():
                rate,corr = lr/(1.-.9**(age+1)),1./(1.-.95**age)
                if mode=='vector':
                    _vector_launch(device,dtype,stream,d,rate,decay,corr,age==1,entries)
                else:
                    al._launch(device,dtype,None,0,n,d,rate,corr,decay,entries)

    @torch.no_grad()
    def step(self,closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        highest = 0.
        for group in self.param_groups:
            shrink = group['lr']*group['weight_decay']
            if shrink>group['peak_pull']:
                if group['peak_pull']<self._leak<=shrink:
                    self._cohorts = None
                group['peak_pull'] = shrink
            highest = max(highest,shrink)
        if self._cohorts is None:
            self._build()
        clock = self._limit/highest if highest>self._limit else 1.
        for device in self._cohorts:
            if device.type=='cuda' and a.triton is not None:
                with torch.cuda.device(device):
                    self._batch(device,torch.cuda.current_stream(device),clock)
            else:
                self._batch(device,None,clock)
        return loss
