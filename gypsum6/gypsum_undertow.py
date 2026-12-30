"""A resolution limit for a priced strip with no interchangeable partner.

The RMS normalizer can turn the return of a vanishing force into a large
impulse. Limit how much of that *entire* impulse can be paid, including its
spring. Sample the raw moments on every update so persistent new evidence
can re-open the channel. Paired operators keep their existing joint rule.
"""
from functools import lru_cache

import torch
from . import aquila as a
from .aquila import tl, triton
from .gypsum2 import _AMPLITUDE, _OVERDRIVE, _REFRESH
from .gypsum_catchment import Sluice
from . import gypsite
from .sill import Sill

_INV = _REFRESH**2/1.e-8


def _reference(p,g,m,rms,unit,n,d,rate,shrink,corr,fresh,history):
    w = p.to(m.dtype)
    x = w/unit
    y = x.clone()
    raw = g.to(m.dtype)*unit
    if history and not fresh:
        support = rms*(corr*_INV)
    else:
        padded = torch.nn.functional.pad(raw.reshape(n,d),(0,-d%128)) if d%128 else raw
        support = padded.reshape(n,-1,128).abs().amax(-1)*_INV
    a._rows(y,raw,m,rms,n,d,rate,shrink,corr)
    power = support.clamp_max_(1.).square_().repeat_interleave(128,-1)[:,:d]
    p.copy_(w+unit*((y-x).reshape(n,d)*power).reshape(p.shape))


if triton is not None:
    _SCALE = tl.constexpr(_INV)

    @triton.jit
    def _solo(p,g,m,r,u,n,d,rate,shrink,corr,fresh,HISTORY:tl.constexpr):
        row,col = 16*tl.program_id(0),128*tl.program_id(1)
        i,j = row+tl.arange(0,16),col+tl.arange(0,128)
        pos = i[:,None].to(tl.int64)*d+j[None,:]
        live = (i<n)[:,None] & (j<d)[None,:]
        unit = tl.load(u)
        w = tl.load(p+pos,live,0.).to(tl.float32)
        raw = tl.load(g+pos,live,0.).to(tl.float32)*unit
        old = tl.load(m+pos,live,0.)
        address = r+i.to(tl.int64)*tl.cdiv(d,128)+tl.program_id(1)
        support = tl.max(tl.abs(raw),1)
        if HISTORY:
            prior = tl.load(address,i<n,0.)*corr
            support = tl.where(fresh!=0,support,prior)
        q = tl.minimum(1.,support*_SCALE)
        x = w/unit
        avg,y = a._chart(raw,old,address,x,i<n,tl.minimum(16,n-row),tl.minimum(128,d-col),d,
                         rate,shrink,corr,16)
        tl.store(m+pos,avg,live)
        tl.store(p+pos,w+unit*((y-x)*(q*q)[:,None]),live)


def _source(dtype,history):
    from triton.compiler import ASTSource
    ty = {torch.float32:'*fp32',torch.float16:'*fp16',torch.bfloat16:'*bf16'}[dtype]
    sig = dict(p=ty,g=ty,m='*fp32',r='*fp32',u='*fp32',n='i64',d='i64',rate='fp32',
               shrink='fp32',corr='fp32',fresh='i32',HISTORY='constexpr')
    return ASTSource(_solo,sig,dict(HISTORY=history))


@lru_cache(48)
def _kernel(device,dtype,history):
    return triton.compile(_source(dtype,history),options={'num_warps':4})


def _route(program):
    # Native programs already dispatch unit cohorts via _unit_batch. Route
    # unmatched reference rows there too, keeping the surrounding order.
    for kind,plan in program:
        if kind!='ordinary':
            yield kind,plan
            continue
        ordinary = []
        for c in plan:
            group,dtype,mode,n,d,_,_,members = c
            if mode!='unit' or members[-1][2] is not None:
                ordinary.append(c)
                continue
            if ordinary:
                yield 'ordinary',ordinary
                ordinary = []
            it = iter(members)
            pairs = [(p,st,q,next(it)[1] if q is not None else None) for p,st,q in it]
            yield 'unit',(group,dtype,n,d,pairs)
        if ordinary:
            yield 'ordinary',ordinary


class Undertow(Sill):
    _history = False

    @classmethod
    def settings(cls):
        return dict(super().settings(),solo_floor=1./_INV,solo_support='previous rms' if cls._history else 'current peak',
                    solo_motion='squared row support on unmatched units in the deferred band')

    def _build(self,restore=False):
        super()._build(restore)
        for dev,program in self._program.items():
            self._program[dev] = tuple(_route(program))

    def _unit_batch(self,stream,clock,group,dtype,n,d,pairs):
        if pairs[-1][2] is not None or not _AMPLITUDE<=group['peak_pull']<_OVERDRIVE:
            return super()._unit_batch(stream,clock,group,dtype,n,d,pairs)
        # Pairing uses the original tensor shape; distinct unpaired shapes
        # can still share one flattened dispatch cohort. They trail all pairs.
        first = len(pairs)-1
        while first and pairs[first-1][2] is None:
            first -= 1
        if first:
            super()._unit_batch(stream,clock,group,dtype,n,d,pairs[:first])
        lr = group['lr']*clock
        shrink = lr*group['weight_decay']
        for i in range(first,len(pairs)):
            p,st,_,_ = pairs[i]
            self._single(stream,p,st,n,d,lr,shrink)

    def _single(self,stream,p,st,n,d,lr,shrink):
        g = gypsite._dense_gradient(p)
        if g is None:
            return
        if 'm' not in st:
            gypsite._init(p,st,n,d,'unit')
        age = st['age'] = st['age']+1
        rate,corr = lr/(1.-.9**(age+1)),1./(1.-.95**age)
        entry = p,g,st['m'],st['rms'],st['unit']
        if stream is not None and a._supports(p,g,st['m']):
            for tensor in entry:
                tensor.record_stream(stream)
            _kernel(p.device,p.dtype,self._history)[((n+15)//16,(d+127)//128,1)](
                *entry,n,d,rate,shrink,corr,int(age==1),self._history,stream=stream.cuda_stream)
        else:
            _reference(*entry,n,d,rate,shrink,corr,age==1,self._history)


class Current(Undertow):
    _history = True


class Riprap(Current,Sluice):
    """Cross the row-history response with both-phase dense resolution."""
