"""Gypsite with a single two-way launch for disjoint dense unit pairs."""
from collections import defaultdict
from functools import lru_cache

import torch

from . import aquila as a
from . import gypsite

triton, tl = a.triton, a.tl

if triton is not None:
    @triton.jit
    def _direction(p,m,r,u,meter,raw,other,own,peer,pos,live,idx,rows,nr,width,d,
                   rate,shrink,corr,reset,coef):
        code = tl.load(meter+idx,rows & (reset==0),0.)
        unit = tl.load(u)
        w = tl.load(p+pos,live,0.).to(tl.float32)
        old = tl.load(m+pos,live,0.)
        x = w/unit
        mean,z = a._move(raw*unit,old,r+idx,x,rows,nr,width,d,rate,shrink,corr)
        tl.store(m+pos,mean,live)
        y = z-x
        if tl.max((peer & ~own).to(tl.int32),0)>0:
            y = a._turn(y,tl.where(own[:,None],0.,other),coef)
        mark = own & ~peer
        survival = tl.where(code==0.,1.,tl.abs(code))
        power = tl.where(mark & (code<0.),.25+.75*survival,1.)
        paid = y*tl.sqrt(power)[:,None]
        limited = tl.minimum(4096.,tl.abs(paid))
        work = tl.sum(limited*limited,1)*(d.to(tl.float32)/width.to(tl.float32))
        after = tl.maximum(5.960464477539063e-8,survival/(1.+work))
        tl.store(meter+idx,tl.where(mark,-after,after),rows)
        tl.store(p+pos,w+unit*paid,live)

    @triton.jit
    def _both(p,g,m,r,u,s,q,h,v,t,b,c,n,d,rate,corr,reset,rate2,corr2,reset2,shrink,coef,
              ALIGNED:tl.constexpr):
        row,col = 16*tl.program_id(0),128*tl.program_id(1)
        i,j = row+tl.arange(0,16),col+tl.arange(0,128)
        pos = i[:,None].to(tl.int64)*d+j[None,:]
        live = (i<n)[:,None] & (j<d)[None,:]
        if ALIGNED:
            pos = tl.max_contiguous(tl.multiple_of(pos,(1,8)),(1,8))
            live = tl.max_constancy(live,(1,8))
        raw = tl.load(g+pos,live,0.).to(tl.float32)
        other = tl.load(h+pos,live,0.).to(tl.float32)
        own = tl.max(tl.abs(raw),1)>0.
        peer = tl.max(tl.abs(other),1)>0.
        idx = i.to(tl.int64)*tl.cdiv(d,128)+tl.program_id(1)
        nr,width = tl.minimum(16,n-row),tl.minimum(128,d-col)
        _direction(p,m,r,u,s,raw,other,own,peer,pos,live,idx,i<n,nr,width,d,rate,shrink,corr,reset,coef)
        _direction(q,v,t,b,c,other,raw,peer,own,pos,live,idx,i<n,nr,width,d,rate2,shrink,corr2,reset2,coef)


def _source(dtype,aligned):
    from triton.compiler import ASTSource
    ty = {torch.float32:'*fp32',torch.float16:'*fp16',torch.bfloat16:'*bf16'}[dtype]
    sig = dict(p=ty,g=ty,m='*fp32',r='*fp32',u='*fp32',s='*fp32',
               q=ty,h=ty,v='*fp32',t='*fp32',b='*fp32',c='*fp32',n='i64',d='i64',
               rate='fp32',corr='fp32',reset='i32',rate2='fp32',corr2='fp32',reset2='i32',
               shrink='fp32',coef='fp32',ALIGNED='constexpr')
    attrs = {(i,):[['tt.divisibility',16]] for i in (0,1,2,6,7,8)} if aligned else {}
    return ASTSource(_both,sig,dict(ALIGNED=aligned),attrs=attrs)


def _waves(aligned):
    # Masked loads cannot take the vectorized path. More lanes keep the two
    # live gradient tiles from spilling scalar registers on gfx942.
    return 4 if aligned else 8


@lru_cache(64)
def _kernel(device,dtype,aligned):
    return triton.compile(_source(dtype,aligned),options={'num_warps':_waves(aligned)})


def _buffers(p,g,st,n,d):
    if 'm' not in st:
        gypsite._init(p,st,n,d,'unit')
    if 'survival' not in st:
        st['survival'] = torch.zeros_like(st['rms'])
    return p,g,st['m'],st['rms'],st['unit'],st['survival']


def _clock(st,lr):
    prev = st['age']
    reset = int(st.get('joint_age',0)!=prev)
    age = st['joint_age'] = st['age'] = prev+1
    return lr/(1.-.9**(age+1)),1./(1.-.95**age),reset


def _try_pair(p,g,st,q,h,sq,n,d,lr,shrink,stream):
    if not (p.is_contiguous() and q.is_contiguous() and g.is_contiguous() and h.is_contiguous()):
        return False
    tensors = _buffers(p,g,st,n,d)+_buffers(q,h,sq,n,d)
    # A gradient can itself be a view of either weight (or moment). Such
    # a pair needs the original sequential observation order, not this grid.
    if not all(x.is_contiguous() for x in tensors[2:6]+tensors[8:]):
        return False
    ptr = tuple(x.data_ptr() for x in tensors)
    spans = sorted((addr,addr+x.nbytes) for addr,x in zip(ptr,tensors))
    if any(left[1]>right[0] for left,right in zip(spans,spans[1:])):
        return False
    aligned = d%8==0 and (ptr[0]|ptr[1]|ptr[2]|ptr[6]|ptr[7]|ptr[8])%16==0
    kernel = _kernel(p.device,p.dtype,aligned)
    for x in tensors:
        x.record_stream(stream)
    kernel[((n+15)//16,(d+127)//128,1)](*tensors,n,d,*_clock(st,lr),*_clock(sq,lr),
                                         shrink,a._EXCHANGE,aligned,stream=stream.cuda_stream)
    return True


class Tandem(gypsite.Gypsite):
    """Same clocks and prices as Gypsite; shared gradient loads on disjoint pairs."""

    @classmethod
    def settings(cls):
        return dict(super().settings(), paired_dispatch='joint read, separate costs and ages',
                    paired_masked_waves=8)

    def _build(self,restore=False):
        super()._build(restore)
        self._runs = {}
        for device,cohorts in self._cohorts.items():
            runs,ordinary = [],[]
            for cohort in cohorts:
                group,dtype,mode,n,d,_,_,members = cohort
                if mode!='unit':
                    ordinary.append(cohort)
                    continue
                if ordinary:
                    runs.append((ordinary,None))
                    ordinary = []
                pairs = []
                it = iter(members)
                for p,st,q in it:
                    pairs.append((p,st,q,next(it)[1] if q is not None else None))
                runs.append((None,(group,dtype,n,d,pairs)))
            if runs and ordinary:
                runs.append((ordinary,None))
            self._runs[device] = runs

    def _batch(self,device,stream,clock):
        runs = self._runs[device]
        if not runs:
            return super()._batch(device,stream,clock)
        # Keep the parent's cohort order, including across groups whose
        # parameters might share storage. Expose just each ordinary run to
        # its original dispatcher; restore our cache even on a bad gradient.
        cohorts = self._cohorts[device]
        try:
            for ordinary,unit in runs:
                if ordinary is None:
                    self._unit_batch(stream,clock,*unit)
                else:
                    self._cohorts[device] = ordinary
                    super()._batch(device,stream,clock)
        finally:
            self._cohorts[device] = cohorts

    def _unit_batch(self,stream,clock,group,dtype,n,d,pairs):
        lr = group['lr']*clock
        shrink = lr*group['weight_decay']
        native = stream is not None and dtype in (torch.float32,torch.float16,torch.bfloat16)
        pending = defaultdict(list)
        for p,st,q,sq in pairs:
            g = gypsite._dense_gradient(p)
            h = gypsite._dense_gradient(q) if q is not None else None
            if native and g is not None and h is not None and _try_pair(p,g,st,q,h,sq,n,d,lr,shrink,stream):
                continue
            a._observe(p,h,st,lr,shrink,pending)
            if q is not None:
                a._observe(q,g,sq,lr,shrink,pending)
        for key,entries in pending.items():
            a._launch(*key,entries,shrink)
