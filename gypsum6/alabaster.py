"""Guarded Gypsum. Dense PyTorch reference and single-pass Triton updates.

    opt = Alabaster(model.parameters(), lr=.009, weight_decay=.01)

Keep the same parameter order and group boundaries on resume. A matrix
adds one scalar per 16×64 tile; the extra coordinate is colocated with the
existing magnitude and momentum count. Vectors and paired elongated tensors
retain Gypsum's exact dispatch. An isolated skinny tensor uses bounded travel.
"""
from collections import defaultdict
from functools import lru_cache
import math

import torch

from . import aquila as a
from .aquila import triton, tl
from . import fluence
from . import gypsum
from . import travertine


def _reference(p, g, m, stats, gain, n, d, lr, shrink, keep, rule, variant):
    prev = stats[..., 0, None, None].clone()
    delta = torch.zeros_like(m)
    a._matrix(delta, g, m, stats, gain, n, d, .2*lr, 0., keep)
    h, k = stats.shape[:2]
    rows = (n - 16*torch.arange(h, device=p.device)).clamp_max(16).to(m.dtype)[:, None, None, None]
    cols = (d - 64*torch.arange(k, device=p.device)).clamp_max(64).to(m.dtype)[None, :, None, None]
    w, raw, u = (a._tiles(x.to(m.dtype), n, d, 16, 64) for x in (p, g, delta))
    mag, memory = stats[..., 0, None, None], stats[..., 2, None, None]
    end, new = rule.apply(w, raw, u, prev, mag, memory, rows, cols, lr, shrink, variant)
    memory.copy_(new)
    p.copy_(a._restore(end, p, n, d))


if triton is not None:
    @triton.jit
    def _matrix(p,g,m,s,gain,n,d,lr,shrink,keep,rho2,RULE:tl.constexpr,VARIANT:tl.constexpr,ALIGNED:tl.constexpr):
        h,b = tl.program_id(0),tl.program_id(1)
        i,j = h*16+tl.arange(0,16),b*64+tl.arange(0,64)
        pos = i[:,None].to(tl.int64)*d+j[None,:]
        live = (i<n)[:,None] & (j<d)[None,:]
        if ALIGNED:
            pos = tl.max_contiguous(tl.multiple_of(pos,(1,8)),(1,8))
            live = tl.max_constancy(live,(1,8))
        nr,nc = tl.minimum(16,n-h*16),tl.minimum(64,d-b*64)
        raw = tl.load(g+pos,live,0.).to(tl.float32)
        addr = s+3*(h.to(tl.int64)*tl.cdiv(d,64)+b)
        oldmag,mem = tl.load(addr),tl.load(addr+2)
        y,mag = a._proposal(raw,m,addr,pos,live,nr,nc,tl.minimum(n,d),keep)
        k = nc.to(tl.float32)
        odds = 1.+(2.*rho2)*(k-1.)/(k+2.)
        step = (.2*lr)*tl.load(gain)*(mag/(mag+1.e-7))*tl.sqrt(2.*odds/(1.+odds))
        w = tl.load(p+pos,live,0.).to(tl.float32)
        out,new = RULE(w,raw,-step*y,oldmag,mag,mem,nr,nc,lr,shrink,VARIANT)
        tl.store(addr+2,new)
        tl.store(p+pos,out,live)

    @triton.jit
    def _rows(p,g,m,s,n,d,rate,shrink,corr,VARIANT:tl.constexpr,ALIGNED:tl.constexpr):
        h,b = tl.program_id(0),tl.program_id(1)
        i,j = h*16+tl.arange(0,16),b*128+tl.arange(0,128)
        pos = i[:,None].to(tl.int64)*d+j[None,:]
        live = (i<n)[:,None] & (j<d)[None,:]
        if ALIGNED:
            pos = tl.max_contiguous(tl.multiple_of(pos,(1,8)),(1,8))
            live = tl.max_constancy(live,(1,8))
        nr,nc = tl.minimum(16,n-h*16),tl.minimum(128,d-b*128)
        w = tl.load(p+pos,live,0.).to(tl.float32)
        grad = tl.load(g+pos,live,0.).to(tl.float32)
        old = tl.load(m+pos,live,0.)
        ms = s+i.to(tl.int64)*tl.cdiv(d,128)+b
        mean,out = travertine.chart(grad,old,ms,w,i<n,nr,nc,d,rate,shrink,corr,VARIANT)
        tl.store(m+pos,mean,live)
        tl.store(p+pos,out,live)

    @triton.jit
    def _bind(entries,n,d,rate,shrink,aux,rho2,TYPE:tl.constexpr,RULE:tl.constexpr,
              VARIANT:tl.constexpr,ALIGNED:tl.constexpr):
        e = entries[0]
        for i in tl.static_range(1,len(entries)):
            if tl.program_id(2)==i:
                e = entries[i]
        p = e[0].to(tl.pointer_type(TYPE))
        g = e[1].to(tl.pointer_type(TYPE))
        m = e[2].to(tl.pointer_type(tl.float32))
        s = e[3].to(tl.pointer_type(tl.float32))
        if ALIGNED:
            p,g,m = tl.multiple_of(p,16),tl.multiple_of(g,16),tl.multiple_of(m,16)
        if RULE is None:
            _rows(p,g,m,s,n,d,rate,shrink,aux,VARIANT,ALIGNED)
        else:
            gain = e[4].to(tl.pointer_type(tl.float32))
            _matrix(p,g,m,s,gain,n,d,rate,shrink,aux,rho2,RULE,VARIANT,ALIGNED)


def _source(dtype, rule, variant, aligned):
    from triton.compiler import ASTSource
    ty = {torch.float32:tl.float32,torch.float16:tl.float16,torch.bfloat16:tl.bfloat16}[dtype]
    args = 5 if rule else 4
    sig = dict(entries=(('u64',)*args,)*a._PACK, n='i64', d='i64', rate='fp32', shrink='fp32',
               aux='fp32', rho2='fp32', TYPE='constexpr', RULE='constexpr', VARIANT='constexpr', ALIGNED='constexpr')
    return ASTSource(_bind,sig,dict(TYPE=ty,RULE=rule.fused if rule else None,VARIANT=variant,ALIGNED=aligned))


@lru_cache(96)
def _kernel(device, dtype, rule, variant, aligned):
    return triton.compile(_source(dtype,rule,variant,aligned),options={'num_warps':1 if rule else 4})


def _launch(device, dtype, rule, variant, n, d, rate, aux, shrink, entries):
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        cols = (d+63)//64 if rule else (d+127)//128
        rho2 = a._stationary(aux) if rule else 0.
        for j in range(0,len(entries),a._PACK):
            batch = entries[j:j+a._PACK]
            packet,aligned = a._packet(batch,d,stream,rule is not None)
            kernel = _kernel(device,dtype,rule,variant,aligned)
            kernel[((n+15)//16,cols,len(batch))](packet,n,d,rate,shrink,aux,rho2,None,None,variant,aligned,
                                                 stream=stream.cuda_stream)


class Alabaster(gypsum.Gypsum):
    """One confirmed-force clock per operator tile. No loss feedback."""
    _rule = fluence
    _variant = 0
    _row = 0

    @classmethod
    def settings(cls):
        return dict(super().settings(), guard=cls._rule.__name__, correction=cls._rule.settings(cls._variant),
                    unpriced_rows=travertine.settings(cls._row) if cls._row is not None else 'original',
                    tile_statistics=3)

    def load_state_dict(self, state_dict):
        # The third statistic can be a float envelope or a signed lane code.
        # Never reinterpret parent or sibling state through raw GPU pointers.
        for saved in state_dict['param_groups']:
            if saved.get('unit_priced') and saved.get('guard_policy') != self.settings():
                raise ValueError('incompatible Gypsum guard state')
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            for p in group['params']:
                st = self.state.get(p)
                if not st or 'm' not in st:
                    continue
                n,d,matrix = a._layout(p)
                shapes = {'m':p.shape}
                if matrix:
                    shapes.update(particles=((n+15)//16,(d+63)//64,3), gain=())
                else:
                    shapes.update(rms=(n,(d+127)//128))
                    if n==1:
                        shapes['anchor'] = ((d+127)//128,)
                    if 'unit' in st:
                        shapes['unit'] = ()
                    if 'survival' in st:
                        shapes['survival'] = shapes['rms']
                for name,shape in shapes.items():
                    x = st.get(name)
                    if not torch.is_tensor(x) or x.shape != shape or x.dtype != a._dtype(p) or x.device != p.device:
                        raise ValueError(f'invalid {name} in Gypsum guard state')
                    # PyTorch may alias a same-device, same-dtype checkpoint.
                    if p.dtype == a._dtype(p):
                        st[name] = x.clone(memory_format=torch.contiguous_format)
                    else:
                        st[name] = x.contiguous()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        state = self.state
        waves = self._waves = defaultdict(list)
        try:
            batches = defaultdict(list)
            for group in self.param_groups:
                params = group['params']
                if not group.get('unit_priced'):
                    a._price_units(params,state)
                    cohorts = defaultdict(list)
                    for p in params:
                        if p.numel() and a._layout(p)[2]:
                            cohorts[p.device].append(p)
                    for cohort in cohorts.values():
                        a._price_group(cohort,state)
                    group.update(unit_priced=True,guard_policy=self.settings())
                lr = group['lr']
                shrink = lr*group['weight_decay']
                pending,other = {},defaultdict(list)
                for p in params:
                    if not p.numel():
                        continue
                    st = state[p]
                    if 'unit' in st:
                        # Missing observations do not change adjacency.
                        key = p.device,p.dtype,p.shape
                        q = pending.pop(key,None)
                        if q is None:
                            pending[key] = p
                            continue
                        if any(t.grad is not None and t.grad.layout!=torch.strided for t in (p,q)):
                            raise RuntimeError('Alabaster requires dense gradients')
                        a._observe(q,p.grad,state[q],lr,shrink,other)
                        a._observe(p,q.grad,st,lr,shrink,other)
                        continue
                    g = p.grad
                    if g is None:
                        continue
                    if g.layout!=torch.strided or not p.is_floating_point():
                        raise RuntimeError('Alabaster requires dense real gradients')
                    d = p.shape[-1] if p.ndim else 1
                    n = p.numel()//d
                    if n==1:
                        self._one(p,d,lr,shrink,waves)
                        continue
                    matrix = 'gain' in st
                    if not matrix and self._row is None:
                        a._observe(p,None,st,lr,shrink,other)
                        continue
                    if 'm' not in st:
                        m = st['m'] = torch.zeros_like(p,dtype=a._dtype(p),memory_format=torch.contiguous_format)
                        if matrix:
                            st['particles'] = m.new_zeros((n+15)//16,(d+63)//64,3)
                        else:
                            st.update(age=0,rms=m.new_zeros(n,(d+127)//128))
                    m = st['m']
                    if matrix:
                        rule,variant = self._rule,self._variant
                        rate,aux = lr,.95/(1.+.2*lr*math.sqrt(d))
                        entry = p,g,m,st['particles'],st['gain']
                    else:
                        rule,variant = None,self._row
                        age = st['age'] = st['age']+1
                        rate,aux = lr/(1.-.9**(age+1)),1./(1.-.95**age)
                        entry = p,g,m,st['rms']
                    if a._supports(p,g,m):
                        batches[p.device,p.dtype,rule,variant,n,d,rate,aux,shrink].append(entry)
                    elif matrix:
                        _reference(*entry,n,d,lr,shrink,aux,rule,variant)
                    else:
                        travertine.reference(*entry,n,d,rate,shrink,aux,variant)
                for p in pending.values():
                    a._observe(p,None,state[p],lr,shrink,other)
                for key,entries in other.items():
                    with torch.cuda.device(key[0]):
                        a._launch(*key,entries,shrink)
            for key,entries in batches.items():
                _launch(*key,entries)
            for (dev,dtype,d,rate,shrink,corr,fresh),entries in waves.items():
                with torch.cuda.device(dev):
                    stream = torch.cuda.current_stream(dev)
                    kernel = gypsum._kernel(dev,dtype)
                    for j in range(0,len(entries),a._PACK):
                        batch = entries[j:j+a._PACK]
                        packet,_ = a._packet(batch,d,stream,False)
                        kernel[((d+127)//128,len(batch),1)](packet,d,rate,shrink,corr,int(fresh),
                                                           self._sign,None,stream=stream.cuda_stream)
        finally:
            del self._waves
        return loss
