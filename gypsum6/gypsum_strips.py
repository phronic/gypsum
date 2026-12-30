"""Charge a strip's decay to its unamplified step, in the same memory pass.

The base proposal is independent of the weights. Evaluate it at the origin
with no spring, then restore the spring at the original position and cap it
by half the *base* proposal. Only the downhill displacement can use credit.
"""
from collections import defaultdict
from functools import lru_cache

import torch

from . import aquila as a
from .aquila import tl, triton
from . import gypsum
from . import gypsite
from . import travertine
from .warbler import _radius


def _reference(p,g,m,rms,n,d,rate,shrink,corr,boost):
    move = torch.zeros_like(m)
    travertine.reference(move,g,m,rms,n,d,rate,0.,corr,0)
    cap = move.abs().mul_(.5)
    w = p.to(m.dtype)
    pull = torch.clamp(shrink*w,-cap,cap)
    p.copy_(w + (move.mul_(boost)-pull))


if triton is not None:
    @triton.jit
    def _tile(p,g,m,s,n,d,rate,shrink,corr,boost):
        h,b = tl.program_id(0),tl.program_id(1)
        i,j = h*16+tl.arange(0,16),b*128+tl.arange(0,128)
        pos = i[:,None].to(tl.int64)*d+j[None,:]
        live = (i<n)[:,None] & (j<d)[None,:]
        grad = tl.load(g+pos,live,0.).to(tl.float32)
        old = tl.load(m+pos,live,0.)
        w = tl.load(p+pos,live,0.).to(tl.float32)
        rms = s+i.to(tl.int64)*tl.cdiv(d,128)+b
        mean,move = travertine.chart(grad,old,rms,0.,i<n,tl.minimum(16,n-h*16),
                                     tl.minimum(128,d-b*128),d,rate,0.,corr,0)
        cap = .5*tl.abs(move)
        pull = tl.maximum(-cap,tl.minimum(cap,shrink*w))
        tl.store(m+pos,mean,live)
        tl.store(p+pos,w+(boost*move-pull),live)

    @triton.jit
    def _packed(entries,n,d,rate,shrink,corr,boost,TYPE:tl.constexpr):
        e = entries[0]
        for i in tl.static_range(1,len(entries)):
            if tl.program_id(2)==i:
                e = entries[i]
        p = e[0].to(tl.pointer_type(TYPE))
        g = e[1].to(tl.pointer_type(TYPE))
        m = e[2].to(tl.pointer_type(tl.float32))
        s = e[3].to(tl.pointer_type(tl.float32))
        _tile(p,g,m,s,n,d,rate,shrink,corr,boost)


def _source(dtype):
    from triton.compiler import ASTSource
    ty = {torch.float32:tl.float32,torch.float16:tl.float16,torch.bfloat16:tl.bfloat16}[dtype]
    sig = dict(entries=(('u64',)*4,)*a._PACK,n='i64',d='i64',rate='fp32',shrink='fp32',
               corr='fp32',boost='fp32',TYPE='constexpr')
    return ASTSource(_packed,sig,dict(TYPE=ty))


@lru_cache(24)
def _kernel(device,dtype):
    return triton.compile(_source(dtype),options={'num_warps':4})


def _launch(device,dtype,stream,n,d,rate,shrink,corr,boost,entries):
    kernel = _kernel(device,dtype)
    for start in range(0,len(entries),a._PACK):
        batch = entries[start:start+a._PACK]
        packet,_ = a._packet(batch,d,stream,False)
        kernel[((n+15)//16,(d+127)//128,len(batch))](packet,n,d,rate,shrink,corr,boost,None,
                                                    stream=stream.cuda_stream)


def run(device,stream,clock,cohort):
    group,dtype,mode,n,d,_,_,members = cohort
    lr = group['lr']*clock
    shrink = lr*group['weight_decay']
    vector = mode=='vector'
    # A vector's Cayley rotation already mixes spring and drive. It can
    # spend credit only in the absence of the spring.
    eligible = lr>0. and not (vector and shrink)
    packets = defaultdict(list)
    for p,st in members:
        g = gypsite._dense_gradient(p)
        if g is None:
            continue
        if 'm' not in st:
            gypsite._init(p,st,n,d,mode)
        gain,cap = st['credit']
        boost = min(gain,cap/lr) if eligible and cap>lr else 1.
        age = st['age'] = st['age']+1
        entry = (p,g,st['m'],st['rms'])
        fused = stream is not None and a._supports(p,g,st['m'])
        if vector:
            if age==1:
                st['anchor'] = (st['m'].new_empty(st['rms'].numel()) if fused else
                                _radius(p.to(st['m'].dtype),d))
            entry += (st['anchor'],)
        if fused:
            # Different initial spreads often yield the *same* live price.
            packets[age,boost].append(entry)
        else:
            rate,corr = lr/(1.-.9**(age+1)),1./(1.-.95**age)
            if vector:
                gypsum._reference(*entry,d,rate*boost,shrink,corr,1.)
            else:
                _reference(*entry,n,d,rate,shrink,corr,boost)
    for (age,boost),entries in packets.items():
        rate,corr = lr/(1.-.9**(age+1)),1./(1.-.95**age)
        if vector:
            gypsite._vector_launch(device,dtype,stream,d,rate*boost,shrink,corr,age==1,entries)
        else:
            _launch(device,dtype,stream,n,d,rate,shrink,corr,boost,entries)
