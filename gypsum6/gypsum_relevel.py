"""Transport strip moments together only on a collective fall in observation units.

An isolated quiet row must not reset its own price. Use the largest row RMS
in the same rectangle for both scales. If even the strongest live signal is
below one refresh of the old envelope, revalue both memories by the same
factor, preserving their ratio. A silent tile is not a change of units.
"""
from functools import lru_cache
from itertools import groupby
import math

import torch
import torch.nn.functional as F

from . import aquila as a
from .aquila import tl, triton
from . import gypsite
from . import gypsum_strips
from .gypsum2 import _REFRESH
from .sill import Sill


def _reference(p,g,m,rms,n,d,rate,shrink,corr,boost,lag):
    # Compute only the change of units here. The ordinary projection,
    # forecast, correlation discount and spring stay exactly as in Gypsum.
    grad = a._tiles(g.to(m.dtype),n,d,16,128)
    h,k = grad.shape[:2]
    nc = (d-128*torch.arange(k,device=p.device)).clamp_max(128)
    peak = grad.abs().amax(-1,keepdim=True)
    sample = peak.squeeze(-1)*((grad/a._safe(peak)).norm(dim=-1)/nc.to(m.dtype).sqrt()[None,:,None])
    now = sample.amax(-1)
    rows = F.pad(rms,(0,0,0,-n%16)) if n%16 else rms
    prior = rows.view(h,16,k).amax(1)
    factor = torch.where((now>0.) & (now<_REFRESH*prior),lag*(now/a._safe(prior)),1.)
    rms.mul_(factor[:,None,:].expand(-1,16,-1).reshape(-1,k)[:n])
    m.copy_(a._restore(a._tiles(m,n,d,16,128)*factor[:,:,None,None],p,n,d))
    gypsum_strips._reference(p,g,m,rms,n,d,rate,shrink,corr,boost)


if triton is not None:
    @triton.jit
    def _tile(p,g,m,s,n,d,rate,shrink,corr,boost,lag):
        h,b = tl.program_id(0),tl.program_id(1)
        i,j = h*16+tl.arange(0,16),b*128+tl.arange(0,128)
        pos = i[:,None].to(tl.int64)*d+j[None,:]
        live = (i<n)[:,None] & (j<d)[None,:]
        grad = tl.load(g+pos,live,0.).to(tl.float32)
        old = tl.load(m+pos,live,0.)
        w = tl.load(p+pos,live,0.).to(tl.float32)
        ptr = s+i.to(tl.int64)*tl.cdiv(d,128)+b
        prev = tl.load(ptr,i<n,0.)
        peak = tl.max(tl.abs(grad),1)
        z = grad/tl.where(peak>0.,peak,1.)[:,None]
        norm = tl.sqrt(tl.sum(z*z,1))
        sample = peak*(norm/tl.sqrt(tl.minimum(128,d-b*128).to(tl.float32)))
        now,prior = tl.max(sample,0),tl.max(prev,0)
        factor = tl.where((now>0.) & (now<.05*prior),lag*(now/tl.where(prior>0.,prior,1.)),1.)
        old = old*factor
        rms = .95*(prev*factor)+.05*sample
        carry = tl.maximum(tl.minimum(old,tl.maximum(0.,grad)),tl.minimum(0.,grad))
        price = tl.maximum(tl.maximum(1.e-8,tl.maximum(corr*rms,sample))[:,None],tl.abs(grad))
        force = (.81*carry+.19*grad)/price
        if d==1:
            discount = tl.full((16,),1.,tl.float32)/tl.maximum(1.,tl.sum((peak>0.).to(tl.float32),0))
        else:
            x = z/tl.where(norm>0.,norm,1.)[:,None]
            charge = tl.sum(x*(tl.sum(x,0)[None,:]-x),1)
            discount = tl.rsqrt(1.+tl.maximum(charge,0.))
        move = (.5385164807134504*rate)*(force*discount[:,None])
        cap = .5*tl.abs(move)
        tl.store(ptr,rms,i<n)
        tl.store(m+pos,.9*old+.1*grad,live)
        tl.store(p+pos,w-(boost*move+tl.maximum(-cap,tl.minimum(cap,shrink*w))),live)

    @triton.jit
    def _packed(entries,n,d,shrink,lag,TYPE:tl.constexpr):
        e = entries[0]
        for i in tl.static_range(1,len(entries)):
            if tl.program_id(2)==i:
                e = entries[i]
        _tile(e[0].to(tl.pointer_type(TYPE)),e[1].to(tl.pointer_type(TYPE)),
              e[2].to(tl.pointer_type(tl.float32)),e[3].to(tl.pointer_type(tl.float32)),
              n,d,e[4],shrink,e[5],e[6],lag)


def _source(dtype):
    from triton.compiler import ASTSource
    ty = {torch.float32:tl.float32,torch.float16:tl.float16,torch.bfloat16:tl.bfloat16}[dtype]
    sig = dict(entries=(('u64',)*4+('fp32',)*3,)*a._PACK,n='i64',d='i64',shrink='fp32',lag='fp32',TYPE='constexpr')
    return ASTSource(_packed,sig,dict(TYPE=ty))


@lru_cache(24)
def _kernel(device,dtype):
    return triton.compile(_source(dtype),options={'num_warps':4})


def _run(device,stream,clock,plan,lag,spring):
    group,dtype,_,n,d,_,_,members = plan
    lr = group['lr']*clock
    shrink = spring(lr,group['weight_decay'])
    packet = []
    def flush():
        if packet:
            size = len(packet)
            packet.extend([packet[-1]]*(a._PACK-size))
            _kernel(device,dtype)[((n+15)//16,(d+127)//128,size)](
                tuple(packet),n,d,shrink,lag,None,stream=stream.cuda_stream)
            packet.clear()
    for p,st in members:
        g = gypsite._dense_gradient(p)
        if g is None:
            continue
        if 'm' not in st:
            gypsite._init(p,st,n,d,'edge')
        age = st['age'] = st['age']+1
        gain,cap = st['credit']
        boost = min(gain,cap/lr) if 0.<lr<cap else 1.
        rate,corr = lr/(1.-.9**(age+1)),1./(1.-.95**age)
        tensors = (p,g,st['m'],st['rms'])
        if stream is not None and a._supports(p,g,st['m']):
            for t in tensors:
                t.record_stream(stream)
            packet.append(tuple(t.data_ptr() for t in tensors)+(rate,corr,boost))
            if len(packet)==a._PACK:
                flush()
        else:
            flush()
            _reference(*tensors,n,d,rate,shrink,corr,boost,lag)
    flush()


def _shifted(member):
    gain,cap = member[1]['credit']
    return cap>0. and (gain-1.)**2 < .5*19.**2


class Cirque(Sill):
    """After a collapse, allow the previous envelope one live scale."""
    _lag = 1.

    @staticmethod
    def _spring(lr,decay):
        return lr*decay

    @classmethod
    def settings(cls):
        return dict(super().settings(),dc_strip_collective_collapse=_REFRESH,dc_strip_lag=cls._lag)

    def _build(self,restore=False):
        super()._build(restore)
        self._relevel = {}
        for dev,program in self._program.items():
            plain,runs = [],[]
            for kind,plan in program:
                if kind!='strip' or plan[2]!='edge':
                    plain.append((kind,plan))
                    continue
                for shifted,members in groupby(plan[-1],_shifted):
                    part = (*plan[:-1],list(members))
                    if shifted:
                        runs.append((plain,part))
                        plain = []
                    else:
                        plain.append((kind,part))
            if runs:
                if plain:
                    runs.append((plain,None))
                self._relevel[dev] = runs

    def _batch(self,device,stream,clock):
        runs = self._relevel.get(device)
        if not runs:
            return super()._batch(device,stream,clock)
        program = self._program[device]
        try:
            for plain,part in runs:
                if plain:
                    self._program[device] = plain
                    super()._batch(device,stream,clock)
                if part is not None:
                    _run(device,stream,clock,part,self._lag,self._spring)
        finally:
            self._program[device] = program


class Till(Cirque):
    """Keep one geometric half of the gap from the release threshold."""
    _lag = 1./math.sqrt(_REFRESH)


class Thaw(Cirque):
    """Put only the origin-dependent spring in series with a joint refresh."""

    @staticmethod
    def _spring(lr,decay):
        # Credit caps the drive at its measured spread. Bound the competing
        # pull to the arbitrary origin without repricing that same drive.
        return lr*decay/(1.+lr/(_REFRESH*_REFRESH))

    @classmethod
    def settings(cls):
        return dict(super().settings(),dc_strip_spring='series conductance with squared refresh')


class Permafrost(Thaw):
    """Use the same spring with the more conservative transport."""
    _lag = Till._lag


class Rime(Thaw):
    """Cap the spring's amplitude by the fraction of new evidence per update."""
    _power = 1

    @classmethod
    def _spring(cls,lr,decay):
        # For a large offset even a bounded rate lets a large spring consume
        # half the useful force. Compete against the RMS refresh in quadrature.
        trust = _REFRESH/math.hypot(_REFRESH,decay)
        return super()._spring(lr,decay)*trust**cls._power

    @classmethod
    def settings(cls):
        return dict(super().settings(),dc_strip_origin_confidence=cls._power)


class Icefall(Rime):
    """Discount by the remaining energy fraction, rather than amplitude."""
    _power = 2
