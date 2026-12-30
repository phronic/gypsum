"""Mill: transport finite exposure in proportion to squared spring strength.

Below the forecast refresh, discarding all spring energy prevents weak
owners from advancing any future work. Instead give the clock the ratio of
squared contraction price to squared nominal rate, capped by one and the
actual impulse headroom of every active group. This changes timing only:
there is no second contraction bill, tensor pass, or optimization state.
"""
from .bedding import _YIELD
from .gypsum2 import _AMPLITUDE, _OVERDRIVE, _REFRESH
from .gypsum_tide import _fraction
from .gypsum_fenestra import Fenestra


class Mill(Fenestra):
    @classmethod
    def settings(cls):
        return dict(super().settings(),charge_transport='(1+b) f / (1+b f)',
                    share='minimum squared decay of charged owners with joint LR and contraction headroom')

    def _clock(self):
        clock = super()._clock()
        if not clock:
            return clock
        exposure,b = 0.,1.
        for group in self.param_groups:
            peak = group['peak_pull']
            if len(self.param_groups)>1 and not any(p.grad is not None and p.numel() for p in group['params']):
                continue
            if peak:
                if not _AMPLITUDE<=peak<_OVERDRIVE:
                    return clock
                decay = group['weight_decay']
                if not decay:
                    return clock
                b = min(b,decay*decay,_YIELD/peak-1.)
                exposure = max(exposure,group.get('exposure',0.))
            lr = group['lr']
            if lr>=_REFRESH:
                return clock
            if lr>.5*_REFRESH:
                b = min(b,_REFRESH/lr-1.)
        if not exposure:
            return clock
        return clock*((1.+b)/(1.+b*_fraction(exposure))**2)
