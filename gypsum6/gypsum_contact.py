"""Paired strip dynamics without an external contraction reference.

A unilateral observation still uses the ordinary single-operator rule.
With both gradients present, repair the proposal in physical units before
steering silent rows and charging travel. Two independent age counters and
survival meters; no new optimizer state.
"""
from functools import lru_cache

import torch
from . import aquila as a
from .aquila import tl, triton
from . import gypsum_backwash
from . import gypsum_capillary
from . import tandem
from .sill import Sill


def _direction(ref,other,n,d,rate,corr,reset,rule):
    p,g,m,r,unit,meter = ref
    w = p.to(m.dtype)
    x = w/unit
    z = x.clone()
    raw = g.to(m.dtype)*unit
    old = a._tiles(m,n,d,16,128)
    if not (n%16 or d%128):
        old = old.clone()  # Without padding the tiles alias the updated mean.
    a._rows(z,raw,m,r,n,d,rate,0.,corr)
    grad = a._tiles(raw,n,d,16,128)
    peer = a._tiles(other.to(m.dtype),n,d,16,128)
    own = grad.ne(0).any(-1)
    mark = own & ~peer.ne(0).any(-1)
    proposal = rule.apply(a._tiles(z-x,n,d,16,128),grad,old,peer,rate)
    motion = a._steer(proposal,torch.where(own[...,None],0.,peer),a._EXCHANGE)
    k = meter.size(1)
    width = (d-128*torch.arange(k,device=p.device)).clamp_max_(128).to(m.dtype)[None,:,None]
    code = a._tiles(meter,n,k,16,1).squeeze(-1)
    move,new = a._pay(motion,mark,torch.zeros_like(code) if reset else code,width,d,1.,.25)
    meter.copy_(a._restore(new[...,None],meter,n,k))
    p.copy_(w.addcmul(a._restore(move,p,n,d),unit))


if triton is not None:
    @triton.jit
    def _pay(p,m,r,u,meter,raw,peer,pos,live,idx,rows,nr,nc,d,rate,corr,reset,coef,RULE:tl.constexpr):
        code = tl.load(meter+idx,rows & (reset==0),0.)
        unit = tl.load(u)
        w = tl.load(p+pos,live,0.).to(tl.float32)
        old = tl.load(m+pos,live,0.)
        x,grad = w/unit,raw*unit
        mean,z = a._move(grad,old,r+idx,x,rows,nr,nc,d,rate,0.,corr)
        tl.store(m+pos,mean,live)
        y = RULE(z-x,grad,old,peer,rate)
        own = tl.max(tl.abs(grad),1)>0.
        seen = tl.max(tl.abs(peer),1)>0.
        if tl.max((seen & ~own).to(tl.int32),0)>0:
            y = a._turn(y,tl.where(own[:,None],0.,peer),coef)
        mark = own & ~seen
        survival = tl.where(code==0.,1.,tl.abs(code))
        power = tl.where(mark & (code<0.),.25+.75*survival,1.)
        paid = y*tl.sqrt(power)[:,None]
        limited = tl.minimum(4096.,tl.abs(paid))
        work = tl.sum(limited*limited,1)*(d.to(tl.float32)/nc.to(tl.float32))
        after = tl.maximum(5.960464477539063e-8,survival/(1.+work))
        tl.store(meter+idx,tl.where(mark,-after,after),rows)
        tl.store(p+pos,w+unit*paid,live)

    @triton.jit
    def _both(p,g,m,r,u,s,q,h,v,t,b,c,n,d,rate,corr,reset,rate2,corr2,reset2,coef,
              RULE:tl.constexpr,ALIGNED:tl.constexpr):
        row,col = 16*tl.program_id(0),128*tl.program_id(1)
        i,j = row+tl.arange(0,16),col+tl.arange(0,128)
        pos = i[:,None].to(tl.int64)*d+j[None,:]
        live = (i<n)[:,None] & (j<d)[None,:]
        if ALIGNED:
            pos = tl.max_contiguous(tl.multiple_of(pos,(1,8)),(1,8))
            live = tl.max_constancy(live,(1,8))
        raw = tl.load(g+pos,live,0.).to(tl.float32)
        peer = tl.load(h+pos,live,0.).to(tl.float32)
        idx = i.to(tl.int64)*tl.cdiv(d,128)+tl.program_id(1)
        nr,nc = tl.minimum(16,n-row),tl.minimum(128,d-col)
        _pay(p,m,r,u,s,raw,peer,pos,live,idx,i<n,nr,nc,d,rate,corr,reset,coef,RULE)
        _pay(q,v,t,b,c,peer,raw,pos,live,idx,i<n,nr,nc,d,rate2,corr2,reset2,coef,RULE)


def _source(dtype,rule,aligned):
    from triton.compiler import ASTSource
    ty = {torch.float32:'*fp32',torch.float16:'*fp16',torch.bfloat16:'*bf16'}[dtype]
    sig = dict(p=ty,g=ty,m='*fp32',r='*fp32',u='*fp32',s='*fp32',
               q=ty,h=ty,v='*fp32',t='*fp32',b='*fp32',c='*fp32',n='i64',d='i64',
               rate='fp32',corr='fp32',reset='i32',rate2='fp32',corr2='fp32',reset2='i32',
               coef='fp32',RULE='constexpr',ALIGNED='constexpr')
    attrs = {(i,):[['tt.divisibility',16]] for i in (0,1,2,6,7,8)} if aligned else {}
    return ASTSource(_both,sig,dict(RULE=rule.fused,ALIGNED=aligned),attrs=attrs)


@lru_cache(48)
def _kernel(device,dtype,rule,aligned):
    return triton.compile(_source(dtype,rule,aligned),options={'num_warps':tandem._waves(aligned)})


def _run(stream,rule,left,right,n,d,first,second):
    tensors = left+right
    if stream is not None and a._supports(*left[:3]) and all(t.is_contiguous() for t in tensors):
        spans = sorted((x.data_ptr(),x.nbytes) for x in tensors)
        if all(start+size<=nxt for (start,size),(nxt,_) in zip(spans,spans[1:])):
            p = left[0]
            aligned = d%8==0 and all(tensors[i].data_ptr()%16==0 for i in (0,1,2,6,7,8))
            kernel = _kernel(p.device,p.dtype,rule,aligned)
            for x in tensors:
                x.record_stream(stream)
            kernel[((n+15)//16,(d+127)//128,1)](*tensors,n,d,*first,*second,a._EXCHANGE,
                                                  None,aligned,stream=stream.cuda_stream)
            return
    _direction(left,right[1],n,d,*first,rule)
    _direction(right,left[1],n,d,*second,rule)


def _routes(program):
    for kind,plan in program:
        if kind!='ordinary':
            yield kind,plan
            continue
        plain = []
        for cohort in plan:
            group,dtype,mode,n,d,_,_,members = cohort
            if mode!='unit' or group['peak_pull'] or members[0][2] is None:
                plain.append(cohort)
                continue
            if plain:
                yield 'ordinary',plain
                plain = []
            it = iter(members)
            yield 'unit',(group,dtype,n,d,[(p,st,q,next(it)[1] if q is not None else None) for p,st,q in it])
        if plain:
            yield 'ordinary',plain


class _Contact(Sill):
    @classmethod
    def settings(cls):
        return dict(super().settings(),unanchored_contact=cls._contact.__name__.rsplit('.',1)[-1])

    def _build(self,restore=False):
        super()._build(restore)
        for dev,program in self._program.items():
            self._program[dev] = tuple(_routes(program))

    def _unit_batch(self,stream,clock,group,dtype,n,d,pairs):
        if group['peak_pull'] or group['weight_decay']:
            return super()._unit_batch(stream,clock,group,dtype,n,d,pairs)
        lr = clock*group['lr']
        for pair in pairs:
            p,st,q,sq = pair
            if q is None or p.grad is None or q.grad is None:
                super()._unit_batch(stream,clock,group,dtype,n,d,(pair,))
                continue
            left,right = tandem._buffers(p,p.grad,st,n,d),tandem._buffers(q,q.grad,sq,n,d)
            _run(stream,self._contact,left,right,n,d,tandem._clock(st,lr),tandem._clock(sq,lr))


class Backwash(_Contact):
    _contact = gypsum_backwash


class Capillary(_Contact):
    _contact = gypsum_capillary
