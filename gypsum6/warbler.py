"""Control relative travel of one-row fields, leaving all matrix routes intact.

For current strip RMS r and its initial value b, pay Aquila's drive times
(3r²+b²)/(r²+3b²). This bounded Padé response is tangent to r/b at unity
but cannot freeze a contracting coordinate. A zero reference abstains. The
reciprocal control has equal and opposite log sensitivity at every radius.
"""
from collections import defaultdict
from functools import lru_cache

import torch
from . import aquila as a
from .aquila import triton, tl


def _radius(x,d):
    v = a._tiles(x,1,d,1,128)
    peak = v.abs().amax(-1,keepdim=True)
    width = (d-128*torch.arange(v.shape[1],device=x.device)).clamp_max(128).to(x.dtype)
    return peak.flatten() * ((v/a._safe(peak)).square().sum(-1).flatten()/width).sqrt()


def _gain(now,ref,reverse):
    scale = a._safe(torch.maximum(now,ref))
    x,y = (now/scale).square(),(ref/scale).square()
    num,den = 3*x+y,x+3*y
    if reverse:
        num,den = den,num
    return torch.where(ref>0.,num/a._safe(den),1.)


if triton is not None:
    @triton.jit
    def _tile(p,g,m,s,anchor,d,rate,shrink,corr,fresh,REVERSE:tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        j = b*128+tl.arange(0,128)[None,:]
        mask = j<d
        width = tl.minimum(128,d-b*128)
        w = tl.load(p+j,mask,0.).to(tl.float32)
        grad = tl.load(g+j,mask,0.).to(tl.float32)
        old = tl.load(m+j,mask,0.)
        peak = tl.max(tl.abs(w),axis=None)
        v = w/tl.where(peak>0.,peak,1.)
        r = peak*tl.sqrt(tl.sum(v*v,axis=None)/width.to(tl.float32))
        if fresh!=0:
            ref = r
            tl.store(anchor+b,ref)
        else:
            ref = tl.load(anchor+b)
        scale = tl.maximum(r,ref)
        scale = tl.where(scale>0.,scale,1.)
        x,y = r/scale,ref/scale
        u,vv = 3.*x*x+y*y,x*x+3.*y*y
        if REVERSE:
            u,vv = vv,u
        gain = tl.where(ref>0.,u/tl.where(vv>0.,vv,1.),1.)
        row = tl.arange(0,1)
        mean,out = a._chart(grad,old,s+b+row,w,row==0,1,width,d,rate*gain,shrink,corr,1)
        tl.store(m+j,mean,mask)
        tl.store(p+j,out,mask)

    @triton.jit
    def _bind(entries,d,rate,shrink,corr,fresh,TYPE:tl.constexpr,REVERSE:tl.constexpr):
        entry = entries[0]
        for i in tl.static_range(1,len(entries)):
            if tl.program_id(1)==i:
                entry = entries[i]
        p = entry[0].to(tl.uint64).to(tl.pointer_type(TYPE))
        g = entry[1].to(tl.uint64).to(tl.pointer_type(TYPE))
        m = entry[2].to(tl.uint64).to(tl.pointer_type(tl.float32))
        s = entry[3].to(tl.uint64).to(tl.pointer_type(tl.float32))
        ref = entry[4].to(tl.uint64).to(tl.pointer_type(tl.float32))
        _tile(p,g,m,s,ref,d,rate,shrink,corr,fresh,REVERSE)


def _source(dtype,reverse):
    from triton.compiler import ASTSource
    t = {torch.float16:tl.float16,torch.float32:tl.float32,torch.bfloat16:tl.bfloat16}[dtype]
    sig = dict(entries=(('u64',)*5,)*a._PACK,d='i64',rate='fp32',shrink='fp32',corr='fp32',
               fresh='i32',TYPE='constexpr',REVERSE='constexpr')
    return ASTSource(_bind,sig,dict(TYPE=t,REVERSE=reverse))


@lru_cache(32)
def _kernel(device,dtype,reverse):
    return triton.compile(_source(dtype,reverse),options={'num_warps':1})


class Warbler(a.Aquila):
    reverse = False

    @classmethod
    def settings(cls):
        return dict(a.Aquila.settings(),vector_impedance='Pade (3 r^2 + b^2)/(r^2 + 3 b^2)',
                    vector_reference='first observed strip RMS; zero abstains',reverse=cls.reverse)

    def _one(self,p,d,lr,shrink,packs):
        g = p.grad
        if g is None:
            return
        if not p.is_floating_point() or g.layout!=torch.strided:
            raise RuntimeError('Warbler requires dense real gradients')
        st = self.state[p]
        if 'm' not in st:
            m = torch.zeros_like(p,dtype=a._dtype(p),memory_format=torch.contiguous_format)
            st.update(m=m,age=0,rms=m.new_zeros(1,(d+127)//128))
        m,rms = st['m'],st['rms']
        fresh = 'anchor' not in st
        age = st['age'] = st['age']+1
        rate,corr = lr/(1.-.9**(age+1)),1./(1.-.95**age)
        if a._supports(p,g,m):
            if fresh:
                st['anchor'] = m.new_empty(rms.numel())
            packs[p.device,p.dtype,d,rate,corr,fresh].append((p,g,m,rms,st['anchor']))
        else:
            current = _radius(p.to(m.dtype),d)
            if fresh:
                st['anchor'] = current
            price = _gain(current,st['anchor'],self.reverse)
            a._rows(p,g,m,rms,1,d,rate*price[None,:,None,None],shrink,corr)

    @torch.no_grad()
    def step(self,closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params = group['params']
            if not group.get('unit_priced'):
                a._price_units(params,self.state)
                cohorts = defaultdict(list)
                for p in params:
                    if p.numel() and p.is_floating_point() and a._layout(p)[2]:
                        cohorts[p.device].append(p)
                for cohort in cohorts.values():
                    a._price_group(cohort,self.state)
                group['unit_priced'] = True
            lr = group['lr']
            shrink = lr*group['weight_decay']
            pending,batches,packs = {},defaultdict(list),defaultdict(list)
            for p in params:
                if not p.numel():
                    continue
                d = p.shape[-1] if p.ndim else 1
                if p.numel()==d:
                    self._one(p,d,lr,shrink,packs)
                elif 'unit' not in self.state[p]:
                    a._observe(p,None,self.state[p],lr,shrink,batches)
                else:
                    key = p.device,p.dtype,p.shape
                    q = pending.pop(key,None)
                    if q is None:
                        pending[key] = p
                        continue
                    if any(t.grad is not None and t.grad.layout!=torch.strided for t in (p,q)):
                        raise RuntimeError('Warbler requires dense real gradients')
                    a._observe(q,p.grad,self.state[q],lr,shrink,batches)
                    a._observe(p,q.grad,self.state[p],lr,shrink,batches)
            for p in pending.values():
                a._observe(p,None,self.state[p],lr,shrink,batches)
            for key,entries in batches.items():
                with torch.cuda.device(key[0]):
                    a._launch(*key,entries,shrink)
            for (dev,dtype,d,rate,corr,fresh),entries in packs.items():
                with torch.cuda.device(dev):
                    stream = torch.cuda.current_stream(dev)
                    kernel = _kernel(dev,dtype,self.reverse)
                    for j in range(0,len(entries),a._PACK):
                        batch = entries[j:j+a._PACK]
                        packet,_ = a._packet(batch,d,stream,False)
                        kernel[((d+127)//128,len(batch),1)](packet,d,rate,shrink,corr,int(fresh),
                            None,self.reverse,stream=stream.cuda_stream)
        return loss


class WarblerReverse(Warbler):
    reverse = True
