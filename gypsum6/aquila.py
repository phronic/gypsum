"""Aquila — GPT-6.3 Astra's standalone paired-operator optimizer.

    from aquila import Aquila
    opt = Aquila(model.parameters(), lr=.006, weight_decay=.01)

Requires PyTorch only. Fused Triton on contiguous CUDA/ROCm FP32, FP16,
BF16 weights. Other dense inputs use the reference path. Stored statistics
are FP32 except for FP64 parameters. No model access and no loss feedback.

Balanced matrices: angular forecast, coherence-constrained spectral update
and an isotropic prior for the energy coincident with the current force.
Other tensors: a scale-normalized force forecast and bounded decay spring.
Within each parameter group, adjacent elongated matrices with equal shape,
dtype and device use matching row strips. Silence can rotate an existing
prediction toward a peer's force without adding energy. Two consecutive
unsupported active observations cost the strip 3/4 of its mature squared
motion, phased in with actual canonical travel. Missing gradients preserve
pair identity. Parameter order and group membership must survive a resume.
"""
from collections import defaultdict
from functools import lru_cache
import math

import torch
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as exc:
    if exc.name != 'triton':
        raise
    triton = tl = None

__all__ = ['Aquila']
_PACK = 8
_EXCHANGE = 1. - math.sqrt(2.)


def _dtype(p):
    return torch.float64 if p.dtype == torch.float64 else torch.float32


def _layout(p):
    d = p.shape[-1] if p.ndim else 1
    n = p.numel() // d
    return n, d, min(n, d) > 1 and max(n, d) <= 8 * min(n, d)


def _safe(x):
    return torch.where(x > 0, x, 1.)


def _price_group(params, state):
    # Zero starts abstain. Reciprocal changes of units leave the center
    # fixed; finite rank bounds the largest allowed relative speed.
    radii = torch.stack([torch.linalg.vector_norm(p, dtype=torch.float64) / math.sqrt(p.numel()) for p in params])
    logs = _safe(radii).log()
    center = logs.sum() / (radii > 0).sum().clamp_min(1)
    limit = radii.new_tensor([min(p.numel() // p.shape[-1], p.shape[-1]) for p in params]).log_().mul_(.5)
    price = torch.where(radii > 0, (logs - center).clamp(-limit, limit).exp(), 1.)
    for p, a in zip(params, price.unbind(), strict=True):
        state[p]['gain'] = a.to(_dtype(p))


def _tiles(x, n, d, r, c):
    x = x.reshape(n, d)
    if n % r or d % c:
        x = F.pad(x, (0, -d % c, 0, -n % r))
    return x.reshape(-1, r, (d+c-1)//c, c).transpose(1, 2)


def _restore(x, p, n, d):
    h, w, r, c = x.shape
    return x.transpose(1, 2).reshape(h*r, w*c)[:n, :d].reshape_as(p)


def _quota(x, k, length, rank):
    # Estimate sign coherence using only rectangles with distinct row
    # and column indices. Subtract the coincident terms from both sums.
    gram = x @ x.mT
    a = x.square()
    trace2 = a.sum((-2, -1), keepdim=True).square()
    same = (a.sum(-1).square().sum(-1) + a.sum(-2).square().sum(-1) - a.square().sum((-2, -1)))[..., None, None]
    g2 = gram.square().sum((-2, -1), keepdim=True)
    pairs = trace2 - same
    risk = torch.where(pairs > trace2 / 1024., ((g2 - same) / _safe(pairs)).clamp(0., 1.), 0.)
    price = (1. + (rank/k - 1.) * risk).rsqrt()
    bound = g2.sqrt().clamp_min(1./k)
    h = gram / bound
    y = (2.*x - h @ x) / bound.sqrt()
    for _ in range(2):
        y = 2.*y - (y @ y.mT) @ y
    z = y - (1. - price) * (h @ y)
    return z * (price * (y.norm(dim=(-2, -1), keepdim=True) / _safe(z.norm(dim=(-2, -1), keepdim=True)))) * length.sqrt()


def _matrix(p, g, m, stats, gain, n, d, rate, shrink, keep):
    h, w = stats.shape[:2]
    sample = _tiles(g.to(m.dtype), n, d, 16, 64)
    peak = sample.abs().amax((-2, -1), keepdim=True)
    v = sample / _safe(peak)
    norm = v.norm(dim=(-2, -1), keepdim=True)
    v = v / _safe(norm)
    mag = peak * norm
    old = _tiles(m, n, d, 16, 64) / _safe(stats[..., 0, None, None])
    cos = ((old / _safe(old.norm(dim=(-2, -1), keepdim=True))) * v).sum((-2, -1), keepdim=True)
    votes = keep * stats[..., 1, None, None] * (1. - cos.clamp(-1., 0.).square())
    mean = (votes * old + v) / (1. + votes)
    stats[..., 0].copy_(mag[..., 0, 0])
    stats[..., 1].copy_(torch.where(mag > 0., 1. + votes, 0.)[..., 0, 0])
    m.copy_(_restore(mean * mag, p, n, d))
    f = .85 * mean + .15 * v
    nr = (n - 16*torch.arange(h, device=p.device)).clamp_max(16).to(m.dtype)[:, None, None, None]
    nc = (d - 64*torch.arange(w, device=p.device)).clamp_max(64).to(m.dtype)[None, :, None, None]
    energy = f.square()
    scale = (.5 * (nr * energy.sum(-1, keepdim=True) + nc * energy.sum(-2, keepdim=True))).sqrt()
    u = _quota(f / _safe(scale), torch.minimum(nr, nc), torch.maximum(nr, nc), min(n, d))
    delta = u * (mag / (mag + 1.e-7)) * gain
    odds = 1. + 2.*_stationary(keep)*(nc-1.)/(nc+2.)
    motion = _restore(delta*(2.*odds/(1.+odds)).sqrt(), p, n, d)
    p.copy_(p.to(m.dtype).mul(1. - shrink).add_(motion, alpha=-rate))


def _rows(p, g, m, rms, n, d, rate, shrink, corr):
    def length(x):
        peak = x.abs().amax((-2, -1), keepdim=True)
        return peak * (x / _safe(peak)).norm(dim=(-2, -1), keepdim=True)

    r = 16 if n > 1 else 1
    g = g.to(m.dtype)
    m.lerp_(g, .1)
    f = _tiles(torch.lerp(m, g, .1), n, d, r, 128)
    grad = _tiles(g, n, d, r, 128)
    h, w = f.shape[:2]
    width = (d - 128*torch.arange(w, device=p.device)).clamp_max(128)
    height = (n - r*torch.arange(h, device=p.device)).clamp_max(r)
    peak = grad.abs().amax(-1, keepdim=True)
    sample = peak.squeeze(-1) * ((grad / _safe(peak)).norm(dim=-1) / width.to(m.dtype).sqrt()[None, :, None])
    rms.lerp_(sample.transpose(1, 2).reshape(-1, w)[:n], .05)
    s = F.pad(rms, (0, 0, 0, -n % r)) if n % r else rms
    den = (corr * s.reshape(h, r, w).transpose(1, 2) + 1.e-8).unsqueeze(-1)
    if n > 1:
        if d == 1:
            # For signed unit scalars the peer projection has gain 1/#live.
            den = den * (f != 0.).sum(-2, keepdim=True).clamp_min(1)
        else:
            x = f / _safe(f.abs().amax(-1, keepdim=True))
            x /= _safe(x.norm(dim=-1, keepdim=True))
            load = (x * (x.sum(-2, keepdim=True) - x)).sum(-1, keepdim=True).clamp_min_(0.)
            den = (1. + load).sqrt() * den
    u = f / den
    weight = _tiles(p.to(m.dtype), n, d, r, 128)
    mag = length(u)
    q = length(u / (1. + d * weight.square())) / _safe(mag)
    step = rate * math.sqrt(.29) / (.04 + q.square()).sqrt()
    rank = torch.minimum(height[:, None], width).to(m.dtype).sqrt()[:, :, None, None]
    cap, pull = step * mag / rank, shrink * length(weight)
    scale = _safe(torch.maximum(cap, pull))
    a, b = (cap / scale).square(), (pull / scale).square()
    out = weight * (1. - shrink * (a / _safe(a+b))) - step * u
    p.copy_(_restore(out, p, n, d))


def _price_units(params, state):
    buckets = defaultdict(list)
    for p in params:
        if p.ndim < 2 or not p.numel() or not p.is_floating_point():
            continue
        n,d,matrix = _layout(p)
        if min(n,d)>1:
            buckets[p.device].append((p,0 if matrix else max(n,d)))
    for cohort in buckets.values():
        if len(cohort)<2 or not any(long for _,long in cohort):
            continue
        r = torch.stack([torch.linalg.vector_norm(p,dtype=torch.float64)/math.sqrt(p.numel())
                         for p,_ in cohort])
        logs = _safe(r).log()
        shift = .5*(logs-logs.sum()/(r>0.).sum().clamp_min(1))
        shift = torch.where(r>0.,shift,0.)
        for (p,long),delta in zip(cohort,shift.unbind(),strict=True):
            if long:
                limit = .5*math.log(long)
                state[p]['unit'] = delta.clamp(-limit,limit).exp().to(_dtype(p))


def _unit(x):
    y = x / _safe(x.abs().amax(-1, keepdim=True))
    return y / _safe(y.norm(dim=-1, keepdim=True))


def _steer(move, peer, b):
    # Keep the zero-exchange control bitwise identical to the independent map.
    q = _unit(peer)
    direction = _unit(_unit(move) - b*q)
    scale = move.abs().amax(-1, keepdim=True)
    length = (move/_safe(scale)).norm(dim=-1, keepdim=True)
    return torch.where((q != 0.).any(-1, keepdim=True) & (b != 0.),
                       (direction*length)*scale, move)


def _pay(y,mark,code,width,d,fresh,mature):
    survival = torch.where(code==0.,1.,code.abs())
    power = torch.where(mark & (code<0.),mature+(fresh-mature)*survival,1.)
    paid = y*power.sqrt()[...,None]
    work = paid.clamp(-4096.,4096.).square().sum(-1)*(d/width)
    after = (survival/(1.+work)).clamp_min(2.**-24)
    return paid,torch.where(mark,-after,after)


def _paired_reference(p,g,m,r,u,h,meter,n,d,rate,shrink,corr,coef,reset,fresh,mature):
    w = p.to(m.dtype)
    x = w/u
    z = x.clone()
    _rows(z,g.to(m.dtype)*u,m,r,n,d,rate,shrink,corr)
    own = _tiles(g,n,d,16,128).ne(0).any(-1)
    peer = _tiles(h.to(m.dtype),n,d,16,128)
    mark = own & ~peer.ne(0).any(-1)
    y = _steer(_tiles(z-x,n,d,16,128),torch.where(own[...,None],0.,peer),coef)
    k = meter.size(1)
    width = (d-128*torch.arange(k,device=p.device)).clamp_max_(128).to(m.dtype)[None,:,None]
    code = _tiles(meter,n,k,16,1).squeeze(-1)
    move,new = _pay(y,mark,torch.zeros_like(code) if reset else code,width,d,fresh,mature)
    meter.copy_(_restore(new[...,None],meter,n,k))
    p.copy_(w.addcmul(_restore(move,p,n,d),u))


def _stationary(keep):
    fresh2 = (1.-.85*keep)**2
    return fresh2/(fresh2+(.85*keep)**2*((1.-keep)/(1.+keep)))


if triton is not None:
    @triton.jit
    def _units(x, norm):
        # Compute the reciprocal once, without overflowing it for tiny norms
        # or losing its precision to underflow for near-maximum norms.
        norm = tl.where(norm > 0., norm, 1.)
        factor = tl.where(norm < 1.17549435e-38, 1.8446744073709552e19,
                          tl.where(norm > 8.50705917e37, 5.421010862427522e-20, 1.))
        return (x*factor)*(1./(norm*factor))

    @triton.jit
    def _balance(f, nr, nc):
        # A unit panel can still contain a disjoint weak row AND column.
        # Native rsqrt can treat a subnormal sum as zero, poisoning the
        # entire subsequent Gram even at a zero-valued intersection.
        ff = f*f
        div2 = .5*(nr*tl.sum(ff,1)[:,None] + nc*tl.sum(ff,0)[None,:])
        small = div2 < 7.52316384526264e-37  # 2^-120
        bits = (f.to(tl.int32,bitcast=True) | div2.to(tl.int32,bitcast=True)) & 0x7fffffff
        if tl.max(tl.where(small,bits,0),axis=None) != 0:
            # No entry above 2^-59 can contribute to a small marginal:
            # half its square alone exceeds 2^-120. Recompute only this
            # exponent window, lifting [2^-149,2^-59] to [2^-37,2^53].
            # Even the largest 16x64 sum then has a finite normal square.
            lift = tl.where(tl.abs(f)<=1.734723475976807e-18,f,0.)*5.192296858534828e33
            sq = lift*lift
            d = .5*(nr*tl.sum(sq,1)[:,None] + nc*tl.sum(sq,0)[None,:])
            div2 = tl.where(small,d,div2)
            f = tl.where(small,lift,f)
        return f*tl.rsqrt(tl.where(div2>0.,div2,1.))

    @triton.jit
    def _proposal(raw, m, base, pos, live, nr, nc, rank, keep):
        peak = tl.max(tl.abs(raw), axis=None)
        v = _units(raw, peak)
        vv = tl.sum(v*v, axis=None)
        v *= tl.rsqrt(tl.where(vv > 0., vv, 1.))
        mag = peak*tl.sqrt(vv)
        old = _units(tl.load(m+pos,live,0.), tl.load(base))
        oo = tl.sum(old*old, axis=None)
        cosine = tl.sum(old*v, axis=None)*tl.rsqrt(tl.where(oo > 0., oo, 1.))
        neg = tl.maximum(-1., tl.minimum(0., cosine))
        votes = keep*tl.load(base+1)*(1.-neg*neg)
        mean = (votes*old+v)*(1./(1.+votes))
        tl.store(base, mag)
        tl.store(base+1, tl.where(mag > 0., 1.+votes, 0.))
        tl.store(m+pos, mag*mean, live)
        x = _balance(.85*mean+.15*v,nr,nc)

        # Astra spectrum, with tile-scalar reciprocals outside vector math.
        h = x.to(tl.float16)
        gram = tl.dot(h,tl.trans(h),out_dtype=tl.float32)
        g2 = tl.sum(gram*gram,axis=None)
        e = h.to(tl.float32)*h.to(tl.float32)
        trace = tl.sum(e,axis=None)
        row,col = tl.sum(e,1),tl.sum(e,0)
        same = tl.sum(row*row,0)+tl.sum(col*col,0)-tl.sum(e*e,axis=None)
        pairs = trace*trace-same
        risk = tl.where(pairs > trace*trace/1024.,
                        tl.minimum(1.,tl.maximum(0.,(g2-same)/tl.where(pairs>0.,pairs,1.))),0.)
        k = tl.minimum(nr,nc)
        price = tl.rsqrt(1.+(rank/k-1.)*risk)
        bound = tl.maximum(tl.sqrt(g2),1./k)
        inv = 1./bound
        gram16 = gram.to(tl.float16)
        y = (2.*x-inv*tl.dot(gram16,h,out_dtype=tl.float32))*tl.rsqrt(bound)
        for _ in tl.static_range(2):
            h = y.to(tl.float16)
            gram_y = tl.dot(h,tl.trans(h),out_dtype=tl.float32)
            y = 2.*y-tl.dot(gram_y.to(tl.float16),h,out_dtype=tl.float32)
        z = y-((1.-price)*inv)*tl.dot(gram16,y.to(tl.float16),out_dtype=tl.float32)
        cost = tl.sum(z*z,axis=None)
        boost = price*tl.sqrt(tl.sum(y*y,axis=None)/tl.where(cost>0.,cost,1.))
        return (tl.sqrt(tl.maximum(nr,nc).to(tl.float32))*boost)*z, mag

    @triton.jit
    def _matrix_tile(p,g,m,s,gain,n,d,rate,shrink,keep,rho2,ALIGNED:tl.constexpr):
        h,b = tl.program_id(0),tl.program_id(1)
        i,j = h*16+tl.arange(0,16),b*64+tl.arange(0,64)
        pos = i[:,None].to(tl.int64)*d+j[None,:]
        live = (i<n)[:,None] & (j<d)[None,:]
        if ALIGNED:
            pos = tl.max_contiguous(tl.multiple_of(pos,(1,8)),(1,8))
            live = tl.max_constancy(live,(1,8))
        nr,nc = tl.minimum(16,n-16*h),tl.minimum(64,d-64*b)
        raw = tl.load(g+pos,live,0.).to(tl.float32)
        start = s+2*(h.to(tl.int64)*tl.cdiv(d,64)+b)
        y,mag = _proposal(raw,m,start,pos,live,nr,nc,tl.minimum(n,d),keep)
        k = nc.to(tl.float32)
        odds = 1.+(2.*rho2)*(k-1.)/(k+2.)
        scale = tl.sqrt(2.*odds/(1.+odds))
        weight = tl.load(p+pos,live,0.).to(tl.float32)
        step = rate*tl.load(gain)*(mag/(mag+1.e-7))*scale
        tl.store(p+pos,(1.-shrink)*weight-step*y,live)

    @triton.jit
    def _bind(entries,n,d,rate,shrink,keep,rho2,TYPE:tl.constexpr,ALIGNED:tl.constexpr):
        ptr = entries[0]
        for z in tl.static_range(1,len(entries)):
            if tl.program_id(2)==z:
                ptr = entries[z]
        p = ptr[0].to(tl.uint64).to(tl.pointer_type(TYPE))
        g = ptr[1].to(tl.uint64).to(tl.pointer_type(TYPE))
        m = ptr[2].to(tl.uint64).to(tl.pointer_type(tl.float32))
        s = ptr[3].to(tl.uint64).to(tl.pointer_type(tl.float32))
        gain = ptr[4].to(tl.uint64).to(tl.pointer_type(tl.float32))
        if ALIGNED:
            p,g,m = tl.multiple_of(p,16),tl.multiple_of(g,16),tl.multiple_of(m,16)
        _matrix_tile(p,g,m,s,gain,n,d,rate,shrink,keep,rho2,ALIGNED)

    @triton.jit
    def _length(x):
        peak = tl.max(tl.abs(x), axis=None)
        v = x/tl.where(peak > 0., peak, 1.)
        return peak*tl.sqrt(tl.sum(v*v, axis=None))

    @triton.jit
    def _chart(grad, old, s, w, mask_row, nr, nc, d, rate, shrink, corr, R: tl.constexpr):
        m = .9*old + .1*grad
        f = .9*m + .1*grad
        peak = tl.max(tl.abs(grad), 1)
        v = grad/tl.where(peak > 0., peak, 1.)[:, None]
        rms = .95*tl.load(s, mask_row, 0.) + .05*(peak*(tl.sqrt(tl.sum(v*v, 1))/tl.sqrt(nc.to(tl.float32))))
        tl.store(s, rms, mask_row)
        price = rms*corr + 1.e-8
        if R > 1:
            if d == 1:
                price *= tl.maximum(1., tl.sum((f != 0.).to(tl.float32), axis=None))
            else:
                peak = tl.max(tl.abs(f), 1)
                z = f/tl.where(peak > 0., peak, 1.)[:, None]
                norm = tl.sqrt(tl.sum(z*z, 1))
                x = z/tl.where(norm > 0., norm, 1.)[:, None]
                charge = tl.maximum(0., tl.sum(x*(tl.sum(x, 0)[None, :] - x), 1))
                price *= tl.sqrt(1. + charge)
        u = f/price[:, None]
        mag = _length(u)
        angular = _length(u/(1. + d*(w*w)))
        q = angular/tl.where(mag > 0., mag, 1.)
        step = rate*.5385164807134504/tl.sqrt(.04+q*q)
        cap = step*mag/tl.sqrt(tl.minimum(nr, nc).to(tl.float32))
        pull = shrink*_length(w)
        peak2 = tl.maximum(cap, pull)
        den = tl.where(peak2 > 0., peak2, 1.)
        a, b = cap/den, pull/den
        brake = a*a/tl.where(peak2 > 0., a*a+b*b, 1.)
        return m, (1.-shrink*brake)*w - step*u

    @triton.jit
    def _edge(entries,n,d,k,rate,shrink,corr,TYPE:tl.constexpr,R:tl.constexpr,ALIGNED:tl.constexpr):
        v = entries[0]
        for j in tl.static_range(1,len(entries)):
            if tl.program_id(1)==j:
                v = entries[j]
        p = v[0].to(tl.uint64).to(tl.pointer_type(TYPE))
        g = v[1].to(tl.uint64).to(tl.pointer_type(TYPE))
        m = v[2].to(tl.uint64).to(tl.pointer_type(tl.float32))
        s = v[3].to(tl.uint64).to(tl.pointer_type(tl.float32))
        tile = tl.program_id(0).to(tl.int64)
        h,b = tile//k,tile%k
        i,j = h*R+tl.arange(0,R),b*128+tl.arange(0,128)
        nr,nc = tl.minimum(R,n-h*R),tl.minimum(128,d-b*128)
        offset = i[:,None]*d+j[None,:]
        inside = j//8<d//8 if ALIGNED else j<d
        mask = (i<n)[:,None] & inside[None,:]
        if ALIGNED:
            p = tl.multiple_of(p,16)
            g = tl.multiple_of(g,16)
            m = tl.multiple_of(m,16)
            offset = tl.max_contiguous(tl.multiple_of(offset,(1,8)),(1,8))
            mask = tl.max_constancy(mask,(1,8))
        w = tl.load(p+offset,mask,0.).to(tl.float32)
        grad = tl.load(g+offset,mask,0.).to(tl.float32)
        old = tl.load(m+offset,mask,0.)
        mean,out = _chart(grad,old,s+i*k+b,w,i<n,nr,nc,d,rate,shrink,corr,R)
        tl.store(m+offset,mean,mask)
        tl.store(p+offset,out,mask)

    @triton.jit(do_not_specialize=['n','d','rate','shrink','corr'])
    def _solo(entries,n,d,rate,shrink,corr):
        h,b,z = tl.program_id(0),tl.program_id(1),tl.program_id(2)
        p,g,m,r,u = entries[0]
        for k in tl.static_range(1,len(entries)):
            if z==k:
                p,g,m,r,u = entries[k]
        i,j = h*16+tl.arange(0,16),b*128+tl.arange(0,128)
        offset = i[:,None].to(tl.int64)*d+j[None,:]
        mask = (i[:,None]<n)&(j[None,:]<d)
        unit = tl.load(u)
        w = tl.load(p+offset,mask,0.).to(tl.float32)
        grad = tl.load(g+offset,mask,0.).to(tl.float32)
        old = tl.load(m+offset,mask,0.)
        meter = r+i.to(tl.int64)*tl.cdiv(d,128)+b
        x = w/unit
        next_m, out = _chart(grad*unit,old,meter,x,i<n,tl.minimum(16,n-h*16),
                               tl.minimum(128,d-b*128),d,rate,shrink,corr,16)
        tl.store(m+offset,next_m,mask)
        # Round the displacement, never round-trip a stationary weight.
        tl.store(p+offset,w+unit*(out-x),mask)

    @triton.jit
    def _turn(delta, peer, coef):
        px = tl.max(tl.abs(delta),1)
        py = tl.max(tl.abs(peer),1)
        x = delta/tl.where(px>0.,px,1.)[:,None]
        y = peer/tl.where(py>0.,py,1.)[:,None]
        xx = tl.sum(x*x,1)
        yy = tl.sum(y*y,1)
        xy = tl.sum(x*y,1)
        k = -coef*tl.sqrt(xx/tl.where(yy>0.,yy,1.))
        norm2 = xx*(1.+coef*coef)+2.*k*xy
        stretch = tl.sqrt(xx/tl.where(xx>0.,norm2,1.))
        shifted = ((x+k[:,None]*y)*stretch[:,None])*px[:,None]
        return tl.where(((px>0.) & (py>0.))[:,None],shifted,delta)

    @triton.jit
    def _sums(a0,b0,a1,b1):
        return a0+a1,b0+b1

    @triton.jit
    def _move(grad,old,s,x,rows,nr,nc,d,rate,shrink,corr):
        mean = .9*old+.1*grad
        f = .9*mean+.1*grad
        peak = tl.max(tl.abs(grad),1)
        v = grad/tl.where(peak>0.,peak,1.)[:,None]
        rms = .95*tl.load(s,rows,0.)+.05*(peak*(tl.sqrt(tl.sum(v*v,1))/tl.sqrt(nc.to(tl.float32))))
        tl.store(s,rms,rows)
        # Only paired priced matrices enter this path: min(n,d)>1.
        peak = tl.max(tl.abs(f),1)
        z = f/tl.where(peak>0.,peak,1.)[:,None]
        length = tl.sqrt(tl.sum(z*z,1))
        z = z/tl.where(length>0.,length,1.)[:,None]
        charge = tl.maximum(0.,tl.sum(z*(tl.sum(z,0)[None,:]-z),1))
        u = f/((rms*corr+1.e-8)*tl.sqrt(1.+charge))[:,None]
        peak = tl.max(tl.abs(u),axis=None)
        v = _units(u,peak)
        ang = v/(1.+d*(x*x))
        mass,angular = tl.reduce((tl.reshape(v*v,(2048,)),tl.reshape(ang*ang,(2048,))),0,_sums)
        step = (rate*.5385164807134504)/tl.sqrt(.04+angular/tl.where(mass>0.,mass,1.))
        mag = peak*tl.sqrt(mass)
        cap = step*mag/tl.sqrt(tl.minimum(nr,nc).to(tl.float32))
        pull = shrink*_length(x)
        scale = tl.maximum(cap,pull)
        den = tl.where(scale>0.,scale,1.)
        ca,pu = cap/den,pull/den
        brake = ca*ca/tl.where(scale>0.,ca*ca+pu*pu,1.)
        return mean,(1.-shrink*brake)*x-step*u

    @triton.jit
    def _paired(p,g,m,r,u,h,meter,n,d,rate,shrink,corr,coef,reset,fresh,mature,ALIGNED:tl.constexpr):
        row,col = 16*tl.program_id(0),128*tl.program_id(1)
        i,j = row+tl.arange(0,16),col+tl.arange(0,128)
        pos = i[:,None].to(tl.int64)*d+j[None,:]
        live = (i<n)[:,None] & (j<d)[None,:]
        if ALIGNED:
            p,g = tl.multiple_of(p,16),tl.multiple_of(g,16)
            m,h = tl.multiple_of(m,16),tl.multiple_of(h,16)
            pos = tl.max_contiguous(tl.multiple_of(pos,(1,8)),(1,8))
            live = tl.max_constancy(live,(1,8))
        idx = i.to(tl.int64)*tl.cdiv(d,128)+tl.program_id(1)
        code = tl.load(meter+idx,(i<n)&(reset==0),0.)
        unit = tl.load(u)
        w = tl.load(p+pos,live,0.).to(tl.float32)
        raw = tl.load(g+pos,live,0.).to(tl.float32)
        other = tl.load(h+pos,live,0.).to(tl.float32)
        old = tl.load(m+pos,live,0.)
        own = tl.max(tl.abs(raw),1)>0.
        peer = tl.max(tl.abs(other),1)>0.
        mark = own & ~peer
        survival = tl.where(code==0.,1.,tl.abs(code))
        power = tl.where(mark & (code<0.),mature+(fresh-mature)*survival,1.)
        width = tl.minimum(128,d-col)
        x = w/unit
        mean,z = _move(raw*unit,old,r+idx,x,i<n,tl.minimum(16,n-row),width,d,rate,shrink,corr)
        tl.store(m+pos,mean,live)
        y = z-x
        if tl.max((peer & ~own).to(tl.int32),0)>0:
            y = _turn(y,tl.where(own[:,None],0.,other),coef)
        paid = y*tl.sqrt(power)[:,None]
        limited = tl.minimum(4096.,tl.abs(paid))
        work = tl.sum(limited*limited,1)*(d.to(tl.float32)/width.to(tl.float32))
        after = tl.maximum(5.960464477539063e-8,survival/(1.+work))
        tl.store(meter+idx,tl.where(mark,-after,after),i<n)
        tl.store(p+pos,w+unit*paid,live)


def _source(dtype, mode, aligned, rows=16):
    from triton.compiler import ASTSource
    if mode=='paired':
        ty = {torch.float32:'*fp32',torch.bfloat16:'*bf16',torch.float16:'*fp16'}[dtype]
        sig = dict(p=ty,g=ty,m='*fp32',r='*fp32',u='*fp32',h=ty,meter='*fp32',n='i64',d='i64',
                   rate='fp32',shrink='fp32',corr='fp32',coef='fp32',reset='i32',fresh='fp32',
                   mature='fp32',ALIGNED='constexpr')
        # Four verified data bases, not the scalar survival field.
        attrs = {(tuple(sig).index(k),): [['tt.divisibility',16]] for k in ('p','g','m','h')} if aligned else {}
        return ASTSource(_paired,sig,dict(ALIGNED=aligned),attrs=attrs)
    t = {torch.float16:tl.float16,torch.bfloat16:tl.bfloat16,torch.float32:tl.float32}[dtype]
    if mode=='matrix':
        sig = dict(entries=(('u64',)*5,)*_PACK,n='i64',d='i64',rate='fp32',shrink='fp32',keep='fp32',
                   rho2='fp32',TYPE='constexpr',ALIGNED='constexpr')
        return ASTSource(_bind,sig,dict(TYPE=t,ALIGNED=aligned))
    sig = dict(entries=(('u64',)*4,)*_PACK,n='i64',d='i64',k='i64',rate='fp32',shrink='fp32',
               corr='fp32',TYPE='constexpr',R='constexpr',ALIGNED='constexpr')
    return ASTSource(_edge,sig,dict(TYPE=t,R=rows,ALIGNED=aligned))


@lru_cache(64)
def _kernel(device,dtype,mode,aligned,rows=16):
    waves = 1 if mode=='matrix' or rows==1 else 4
    return triton.compile(_source(dtype,mode,aligned,rows),options={'num_warps':waves})


def _packet(entries,d,stream,matrix):
    pointers = []
    align = d*4 if matrix else d
    for entry in entries:
        for t in entry:
            t.record_stream(stream)
        args = tuple(t.data_ptr() for t in entry)
        align |= args[0] | args[1] | args[2]
        pointers.append(args)
    pointers.extend([pointers[-1]]*(_PACK-len(entries)))
    return tuple(pointers),align%(64 if matrix else 16)==0


def _launch(device,dtype,mode,n,d,rate,aux,entries,shrink):
    stream = torch.cuda.current_stream(device)
    for start in range(0,len(entries),_PACK):
        batch = entries[start:start+_PACK]
        if mode=='solo':
            for entry in batch:
                for t in entry:
                    t.record_stream(stream)
            _solo[((n+15)//16,(d+127)//128,len(batch))](tuple(batch),n,d,rate,shrink,aux,num_warps=4)
            continue
        packet,aligned = _packet(batch,d,stream,mode=='matrix')
        if mode=='matrix':
            kernel = _kernel(device,dtype,mode,aligned)
            kernel[((n+15)//16,(d+63)//64,len(batch))](packet,n,d,rate,shrink,aux,_stationary(aux),None,
                                                       aligned,stream=stream.cuda_stream)
        else:
            r = 16 if n>1 else 1
            # A vector uses one wave. Vectorizing that wave changes the reduction
            # tree (and hence the RMS state) even when its addresses are aligned.
            aligned = r>1 and aligned
            k = (d+127)//128
            kernel = _kernel(device,dtype,mode,aligned,r)
            kernel[((n+r-1)//r*k,len(batch),1)](packet,n,d,k,rate,shrink,aux,None,r,aligned,stream=stream.cuda_stream)


def _supports(p,g,m):
    return (triton is not None and p.is_cuda and p.dtype in (torch.float32,torch.float16,torch.bfloat16)
            and p.is_contiguous() and g.is_contiguous() and m.is_contiguous())


def _observe(p,peer,st,lr,shrink,batches):
    g = p.grad
    if g is None:
        return
    if not p.is_floating_point() or g.layout!=torch.strided:
        raise RuntimeError('Aquila requires dense real gradients')
    n,d,matrix = _layout(p)
    if 'm' not in st:
        m = st['m'] = torch.zeros_like(p,dtype=_dtype(p),memory_format=torch.contiguous_format)
        if matrix:
            st['particles'] = m.new_zeros((n+15)//16,(d+63)//64,2)
        else:
            st.update(rms=m.new_zeros(n,(d+127)//128),age=0)
    m = st['m']
    fused = _supports(p,g,m)
    if matrix:
        rate,keep = .2*lr,.95/(1.+.2*lr*math.sqrt(d))
        entry = p,g,m,st['particles'],st['gain']
        if fused:
            batches[p.device,p.dtype,'matrix',n,d,rate,keep].append(entry)
        else:
            _matrix(*entry,n,d,rate,shrink,keep)
        return
    age = st['age'] = st['age']+1
    rate,corr = lr/(1.-.9**(age+1)),1./(1.-.95**age)
    r = st['rms']
    if 'unit' not in st:
        if fused:
            batches[p.device,p.dtype,'edge',n,d,rate,corr].append((p,g,m,r))
        else:
            _rows(p,g,m,r,n,d,rate,shrink,corr)
        return
    u = st['unit']
    if peer is None:
        if fused:
            batches[p.device,p.dtype,'solo',n,d,rate,corr].append((p,g,m,r,u))
        else:
            w = p.to(m.dtype)
            x = w/u
            out = x.clone()
            _rows(out,g.to(m.dtype)*u,m,r,n,d,rate,shrink,corr)
            p.copy_(w.addcmul(out.sub_(x),u))
        return
    if 'survival' not in st:
        st['survival'] = torch.zeros_like(r)
    reset = int(st.get('joint_age',0)!=age-1)
    st['joint_age'] = age
    tensors = p,g,m,r,u,peer,st['survival']
    args = (*tensors,n,d,rate,shrink,corr,_EXCHANGE,reset,1.,.25)
    if not fused or not peer.is_contiguous() or not st['survival'].is_contiguous():
        _paired_reference(*args)
        return
    aligned = d%8==0 and not ((p.data_ptr()|g.data_ptr()|m.data_ptr()|peer.data_ptr())%16)
    with torch.cuda.device(p.device):
        stream = torch.cuda.current_stream(p.device)
        for t in tensors:
            t.record_stream(stream)
        kernel = _kernel(p.device,p.dtype,'paired',aligned)
        kernel[((n+15)//16,(d+127)//128,1)](*args,aligned,stream=stream.cuda_stream)


class Aquila(torch.optim.Optimizer):
    """Dense optimizer with one full moment and small per-panel state."""

    def __init__(self, params, lr=.006, weight_decay=.01):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))

    def add_param_group(self,group):
        for key in ('lr','weight_decay'):
            v = group.get(key,self.defaults[key])
            if not math.isfinite(v) or v<0.:
                raise ValueError(f'{key} must be finite and nonnegative')
        torch.optim.Optimizer.add_param_group(self,group)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # Optimizer.load_state_dict normally narrows FP32 moments to FP16.
        for saved, group in zip(state_dict['param_groups'], self.param_groups, strict=True):
            for key, p in zip(saved['params'], group['params'], strict=True):
                if p.dtype != _dtype(p):
                    for name, value in state_dict['state'].get(key, {}).items():
                        if torch.is_tensor(value):
                            self.state[p][name] = value.to(device=p.device, dtype=_dtype(p), copy=True)

    @staticmethod
    def settings():
        return dict(matrix_tile=[16,64], matrix_aspect_max=8, vote_decay=.95, forecast=.85,
                    gains='relative initialization RMS, exponent 1 for panels and 1/2 for elongated',
                    spectrum='3 cubic turns and coherence quota, stationary coincidence factor',
                    pair_floor=1./1024., taper=1.e-7, rms=.2, matrix_products='fp16 on Triton',
                    edge_tile=[16,128], betas=[.9,.95], eps=1.e-8, spring='work bounded',
                    clock='canonical survival/(1+d*mean(movement²)), floor 2^-24',
                    exposure='unsupported own live strip twice', exchange=_EXCHANGE,
                    fresh_power=1., mature_power=.25, packet_size=_PACK, paired_waves=4,
                    vector_reduction='one wave, scalar lanes')

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params = group['params']
            if not group.get('unit_priced'):
                _price_units(params,self.state)
                cohorts = defaultdict(list)
                for p in params:
                    if p.numel() and p.is_floating_point() and _layout(p)[2]:
                        cohorts[p.device].append(p)
                for cohort in cohorts.values():
                    _price_group(cohort,self.state)
                group['unit_priced'] = True
            lr = group['lr']
            shrink = lr*group['weight_decay']
            pending = {}
            batches = defaultdict(list)
            for p in params:
                if not p.numel():
                    continue
                st = self.state[p]
                if 'unit' not in st:
                    _observe(p,None,st,lr,shrink,batches)
                    continue
                key = p.device,p.dtype,p.shape
                q = pending.pop(key,None)
                if q is None:
                    pending[key] = p
                    continue
                if any(t.grad is not None and t.grad.layout!=torch.strided for t in (p,q)):
                    raise RuntimeError('Aquila requires dense real gradients')
                _observe(q,p.grad,self.state[q],lr,shrink,batches)
                _observe(p,q.grad,st,lr,shrink,batches)
            for p in pending.values():
                _observe(p,None,self.state[p],lr,shrink,batches)
            for key, entries in batches.items():
                with torch.cuda.device(key[0]):
                    _launch(*key,entries,shrink)
        return loss
