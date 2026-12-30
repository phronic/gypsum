"""Gypsum: redistribute the unconstrained part of a one-row update.

Let v be Warbler's step orthogonal to the current gradient. In a strip of
RMS radius r, form D_i=(w_i²-r²)/(w_i²+r²), zero at the origin. The vector
z=Proj_{g,v}^perp(Dv) is the steepest local change of the signed energy
sum D_i v_i² at constant current work and travel. The Cayley pair replaces
v by ((V-Z)v ± 2V z)/(V+Z), where V=v.v, Z=z.z. Thus both signs conserve
length and gradient work at common state; the difference of the two new
signed energies is 8V(V-Z)Z/(V+Z)^2 >= 0 since Z<=V. Degenerate strips
abstain. No extra parameter-sized state. Other fields follow Warbler.
"""
from collections import defaultdict
from functools import lru_cache

import torch
from . import aquila as a
from .aquila import tl, triton
from .warbler import Warbler, _gain, _radius


def _redistribute(w, g, y, width, sign):
    def centered(u, axis):
        return u - axis*((axis*u).sum(-1, True)/a._safe(axis.square().sum(-1, True)))

    def normalized(x):
        return x / a._safe(x.abs().amax(-1, True))

    weight = normalized(w).square()
    mean = weight.sum(-1, True)/width
    contrast = (weight-mean)/a._safe(weight+mean)
    force = normalized(g)
    top = y.abs().amax(-1, True)
    v = centered(y/a._safe(top), force)
    z = centered(centered(contrast*v, force), v)
    vv, zz = v.square().sum(-1, True), z.square().sum(-1, True)
    turn = 2.*(sign*vv*z-zz*v)/a._safe(vv+zz)
    return y + top*turn


def _reference(p, g, m, rms, anchor, d, rate, shrink, corr, sign):
    w = p.to(m.dtype)
    out = w.clone()
    quote = _gain(_radius(w, d), anchor, False)
    a._rows(out, g, m, rms, 1, d, rate*quote[None,:,None,None], shrink, corr)
    width = (d-128*torch.arange(anchor.numel(), device=w.device)).clamp_max(128).to(m.dtype)
    strips = [a._tiles(t, 1, d, 1, 128) for t in (w,g.to(m.dtype),out-w)]
    move = _redistribute(*strips, width[None,:,None,None], sign)
    p.copy_(w + a._restore(move, p, 1, d))


if triton is not None:
    @triton.jit
    def _center(u, axis, norm):
        return u-axis*(tl.sum(u*axis, axis=None)/tl.where(norm>0., norm, 1.))

    @triton.jit
    def _tile(p,g,m,s,anchor,d,rate,shrink,corr,fresh,sign):
        b = tl.program_id(0).to(tl.int64)
        j = b*128+tl.arange(0,128)[None,:]
        mask = j<d
        width = tl.minimum(128,d-b*128)
        w = tl.load(p+j,mask,0.).to(tl.float32)
        grad = tl.load(g+j,mask,0.).to(tl.float32)
        old = tl.load(m+j,mask,0.)
        peak = tl.max(tl.abs(w),axis=None)
        x = a._units(w,peak)
        xx = x*x
        average = tl.sum(xx,axis=None)/width.to(tl.float32)
        r = peak*tl.sqrt(average)
        if fresh!=0:
            ref = r
            tl.store(anchor+b,r)
        else:
            ref = tl.load(anchor+b)
        scale = tl.maximum(r,ref)
        scale = tl.where(scale>0.,scale,1.)
        ratio,base = r/scale,ref/scale
        num,den = 3.*ratio*ratio+base*base,ratio*ratio+3.*base*base
        gain = tl.where(ref>0.,num/tl.where(den>0.,den,1.),1.)
        row = tl.arange(0,1)
        mean,out = a._chart(grad,old,s+b+row,w,row==0,1,width,d,rate*gain,shrink,corr,1)
        tl.store(m+j,mean,mask)
        contrast = (xx-average)/tl.where(xx+average>0.,xx+average,1.)
        force = a._units(grad,tl.max(tl.abs(grad),axis=None))
        gg = tl.sum(force*force,axis=None)
        move = out-w
        top = tl.max(tl.abs(move),axis=None)
        v = _center(a._units(move,top),force,gg)
        vv = tl.sum(v*v,axis=None)
        z = _center(_center(contrast*v,force,gg),v,vv)
        zz = tl.sum(z*z,axis=None)
        turn = 2.*(sign*vv*z-zz*v)/tl.where(vv+zz>0.,vv+zz,1.)
        tl.store(p+j,out+top*turn,mask)

    @triton.jit
    def _bind(entries,d,rate,shrink,corr,fresh,sign,TYPE:tl.constexpr):
        entry = entries[0]
        for i in tl.static_range(1,len(entries)):
            if tl.program_id(1)==i:
                entry = entries[i]
        p = entry[0].to(tl.uint64).to(tl.pointer_type(TYPE))
        g = entry[1].to(tl.uint64).to(tl.pointer_type(TYPE))
        m = entry[2].to(tl.uint64).to(tl.pointer_type(tl.float32))
        s = entry[3].to(tl.uint64).to(tl.pointer_type(tl.float32))
        anchor = entry[4].to(tl.uint64).to(tl.pointer_type(tl.float32))
        _tile(p,g,m,s,anchor,d,rate,shrink,corr,fresh,sign)


def _source(dtype):
    from triton.compiler import ASTSource
    t = {torch.float16:tl.float16,torch.float32:tl.float32,torch.bfloat16:tl.bfloat16}[dtype]
    sig = dict(entries=(('u64',)*5,)*a._PACK,d='i64',rate='fp32',shrink='fp32',corr='fp32',
               fresh='i32',sign='fp32',TYPE='constexpr')
    return ASTSource(_bind,sig,dict(TYPE=t))


@lru_cache(24)
def _kernel(device,dtype):
    return triton.compile(_source(dtype),options={'num_warps':1})


class Gypsum(Warbler):
    _sign = 1.

    @classmethod
    def settings(cls):
        return dict(super().settings(),redistribution='Cayley of work-orthogonal energy contrast',
                    rotation_sign=cls._sign,coordinate_scale='instantaneous strip RMS')

    def _one(self,p,d,lr,shrink,packs):
        g = p.grad
        if g is None:
            return
        if g.layout!=torch.strided or not p.is_floating_point():
            raise RuntimeError('Gypsum requires dense real gradients')
        st = self.state[p]
        if 'm' not in st:
            m = st['m'] = torch.zeros_like(p,dtype=a._dtype(p),memory_format=torch.contiguous_format)
            st.update(age=0,rms=m.new_zeros(1,(d+127)//128))
        m,r = st['m'],st['rms']
        fresh = 'anchor' not in st
        age = st['age'] = st['age']+1
        rate,corr = lr/(1.-.9**(age+1)),1./(1.-.95**age)
        if a._supports(p,g,m):
            if fresh:
                st['anchor'] = m.new_empty(r.numel())
            self._waves[p.device,p.dtype,d,rate,shrink,corr,fresh].append((p,g,m,r,st['anchor']))
        else:
            if fresh:
                st['anchor'] = _radius(p.to(m.dtype),d)
            _reference(p,g,m,r,st['anchor'],d,rate,shrink,corr,self._sign)

    @torch.no_grad()
    def step(self,closure=None):
        # Warbler routes every other field. Buffer independent one-row launches
        # for this call only, retaining separate shrinkage for each group.
        self._waves = defaultdict(list)
        try:
            loss = super().step(closure)
            for (dev,dtype,d,rate,shrink,corr,fresh),entries in self._waves.items():
                with torch.cuda.device(dev):
                    stream = torch.cuda.current_stream(dev)
                    kernel = _kernel(dev,dtype)
                    for j in range(0,len(entries),a._PACK):
                        batch = entries[j:j+a._PACK]
                        packet,_ = a._packet(batch,d,stream,False)
                        kernel[((d+127)//128,len(batch),1)](packet,d,rate,shrink,corr,int(fresh),
                            self._sign,None,stream=stream.cuda_stream)
            return loss
        finally:
            del self._waves


class GypsumReverse(Gypsum):
    _sign = -1.
