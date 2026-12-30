"""One normalized-gradient lookahead on Gypsum5's free matrix route."""
from functools import lru_cache
from itertools import groupby
import math

import torch

from . import aquila as a
from .aquila import _tiles, _restore, _quota, _safe, tl, triton
from . import gypsite
from .gypsum2 import Gypsum2
from .gypsum5 import Gypsum5
from .gypsum_relevel import _run as _shifted_strip


def _stationary(keep):
    # Steady forecast retention is keep; looking ahead once gives keep**2
    # mass to the previous forecast. Same odds correction as Aquila.
    history = keep * keep
    fresh2 = (1. - history)**2
    return fresh2 / (fresh2 + history**2 * (1. - keep) / (1. + keep))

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
    # A second forecast with the same evidence weights, for motion only.
    fresh = (1. + votes).reciprocal()
    f = (votes * fresh) * mean + fresh * v
    nr = (n - 16*torch.arange(h, device=p.device)).clamp_max(16).to(m.dtype)[:, None, None, None]
    nc = (d - 64*torch.arange(w, device=p.device)).clamp_max(64).to(m.dtype)[None, :, None, None]
    energy = f.square()
    scale = (.5 * (nr * energy.sum(-1, keepdim=True) + nc * energy.sum(-2, keepdim=True))).sqrt()
    u = _quota(f / _safe(scale), torch.minimum(nr, nc), torch.maximum(nr, nc), min(n, d))
    delta = u * (mag / (mag + 1.e-7)) * gain
    odds = 1. + 2.*_stationary(keep)*(nc-1.)/(nc+2.)
    motion = _restore(delta*(2.*odds/(1.+odds)).sqrt(), p, n, d)
    p.copy_(p.to(m.dtype).mul(1. - shrink).add_(motion, alpha=-rate))


if triton is not None:
    @triton.jit
    def _proposal(raw, m, base, pos, live, nr, nc, rank, keep):
        peak = tl.max(tl.abs(raw), axis=None)
        v = a._units(raw, peak)
        vv = tl.sum(v*v, axis=None)
        v *= tl.rsqrt(tl.where(vv > 0., vv, 1.))
        mag = peak*tl.sqrt(vv)
        old = a._units(tl.load(m+pos,live,0.), tl.load(base))
        oo = tl.sum(old*old, axis=None)
        cosine = tl.sum(old*v, axis=None)*tl.rsqrt(tl.where(oo > 0., oo, 1.))
        neg = tl.maximum(-1., tl.minimum(0., cosine))
        votes = keep*tl.load(base+1)*(1.-neg*neg)
        fresh = 1./(1.+votes)
        mean = (votes*old+v)*fresh
        tl.store(base, mag)
        tl.store(base+1, tl.where(mag > 0., 1.+votes, 0.))
        tl.store(m+pos, mag*mean, live)
        x = a._balance((votes*fresh)*mean+fresh*v,nr,nc)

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


def _source(dtype, aligned):
    from triton.compiler import ASTSource
    signature = dict(entries=(('u64',)*5,)*a._PACK,n='i64',d='i64',rate='fp32',shrink='fp32',keep='fp32',
                     rho2='fp32',TYPE='constexpr',ALIGNED='constexpr')
    ty = {torch.float32:tl.float32,torch.float16:tl.float16,torch.bfloat16:tl.bfloat16}[dtype]
    return ASTSource(_bind,signature,dict(TYPE=ty,ALIGNED=aligned))


@lru_cache(64)
def _kernel(device,dtype,aligned):
    return triton.compile(_source(dtype,aligned),options={'num_warps':1})


def _run(device,stream,clock,group,dtype,n,d,root,grid,members):
    lr = group['lr']*clock
    rate,shrink = .2*lr,lr*group['weight_decay']
    keep = .95/(1.+rate*root)
    entries = []
    for p,st in members:
        g = gypsite._dense_gradient(p)
        if g is None:
            continue
        if 'm' not in st:
            gypsite._init(p,st,n,d,'free')
        entry = p,g,st['m'],st['particles'],st['gain']
        if stream is not None and a._supports(p,g,st['m']):
            entries.append(entry)
        else:
            _matrix(*entry,n,d,rate,shrink,keep)
    for start in range(0,len(entries),a._PACK):
        chunk = entries[start:start+a._PACK]
        ptrs,aligned = a._packet(chunk,d,stream,True)
        _kernel(device,dtype,aligned)[(*grid,len(chunk))](ptrs,n,d,rate,shrink,keep,_stationary(keep),None,
                                                         aligned,stream=stream.cuda_stream)


def _parts(program):
    for kind,plan in program:
        if kind=='ordinary':
            for cohort in plan:
                group,dtype,mode,n,d,_,_,members = cohort
                if mode!='free':
                    yield kind,[cohort]
                    continue
                for matrix,part in groupby(members,lambda member: member[0].ndim==2):
                    if matrix:
                        yield 'lookahead',(group,dtype,n,d,math.sqrt(d),((n+15)//16,(d+63)//64),list(part))
                    else:
                        yield kind,[(*cohort[:-1],list(part))]
        elif kind=='free':
            for matrix,part in groupby(plan[-1],lambda member: member[0].ndim==2):
                yield 'lookahead' if matrix else kind,(*plan[:-1],list(part))
        else:
            yield kind,plan


class Gypsum6Nesterov(Gypsum5):
    """Reuse the current observation once for direction, never for state."""
    def _build(self,restore=False):
        super()._build(restore)
        self._lookahead = {}
        for device,program in self._program.items():
            actions = []
            for ordinary,shifted in self._relevel.get(device,[(program,None)]):
                actions.extend(_parts(ordinary))
                if shifted is not None:
                    actions.append(('shifted',shifted))
            if any(kind=='lookahead' for kind,_ in actions):
                self._lookahead[device] = actions

    def _batch(self,device,stream,clock):
        actions = self._lookahead.get(device)
        if actions is None:
            return super()._batch(device,stream,clock)
        program = self._program[device]
        try:
            for kind,plan in actions:
                if kind=='lookahead':
                    _run(device,stream,clock,*plan)
                elif kind=='shifted':
                    _shifted_strip(device,stream,clock,plan,self._lag,self._spring)
                else:
                    self._program[device] = ((kind,plan),)
                    Gypsum2._batch(self,device,stream,clock)
        finally:
            self._program[device] = program
