"""Gypsite with direct host argument packing for native free matrices."""
import math

import torch

from . import aquila as a
from . import gypsite


def _free_batch(device, stream, clock, group, dtype, n, d, root_d, grid, members):
    lr = group['lr'] * clock
    rate = .2 * lr
    decay = lr * group['weight_decay']
    keep = .95 / (1. + rate * root_d)
    # Keep owners, not addresses. As in Gypsite, all eager updates and gradient
    # checks in this cohort precede its first native launch.
    entries, grads = [], []
    for member in members:
        p, st = member
        g = p.grad
        if g is None:
            continue
        if g.layout != torch.strided:
            raise RuntimeError('Gypsite requires dense gradients')
        if 'm' not in st:
            gypsite._init(p, st, n, d, 'free')
        if p.is_contiguous() and g.is_contiguous():
            # Reuse the cohort's owner pair instead of building a five-tensor
            # tuple per entry. Hold this observation even if .grad is rebound.
            entries.append(member)
            grads.append(g)
        else:
            a._matrix(p, g, st['m'], st['particles'], st['gain'], n, d, rate, decay, keep)
    if not entries:
        return

    rho = a._stationary(keep)
    handle = stream.cuda_stream
    # Reuse one packet builder within the call; no batch slices, generator
    # frames, device synchronizations or addresses retained between steps.
    width = a._PACK
    rows = [None] * width
    total = len(entries)
    for start in range(0, total, width):
        count = min(width, total - start)
        bits = d * 4
        for i in range(count):
            index = start + i
            p, st = entries[index]
            g = grads[index]
            m, particles, gain = st['m'], st['particles'], st['gain']
            p.record_stream(stream)
            g.record_stream(stream)
            m.record_stream(stream)
            particles.record_stream(stream)
            gain.record_stream(stream)
            pw, pg, pm = p.data_ptr(), g.data_ptr(), m.data_ptr()
            bits |= pw | pg | pm
            rows[i] = pw, pg, pm, particles.data_ptr(), gain.data_ptr()
        for i in range(count, width):
            rows[i] = rows[count - 1]
        aligned = bits % 64 == 0
        kernel = a._kernel(device, dtype, 'matrix', aligned)
        kernel[(*grid, count)](tuple(rows), n, d, rate, decay, keep, rho, None,
                               aligned, stream=handle)


class Lamina(gypsite.Gypsite):
    @classmethod
    def settings(cls):
        return dict(super().settings(), dispatch='Lamina: direct free matrix packets')

    def _build(self, restore=False):
        super()._build(restore)
        self._runs = {}
        for device, cohorts in self._cohorts.items():
            if device.type != 'cuda' or a.triton is None:
                continue
            runs, ordinary = [], []
            for cohort in cohorts:
                group, dtype, mode, n, d, _, _, members = cohort
                if mode != 'free' or dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    ordinary.append(cohort)
                    continue
                if ordinary:
                    runs.append((ordinary, None))
                    ordinary = []
                grid = (n + 15) // 16, (d + 63) // 64
                runs.append((None, (group, dtype, n, d, math.sqrt(d), grid, members)))
            if runs:
                if ordinary:
                    runs.append((ordinary, None))
                self._runs[device] = runs

    def _batch(self, device, stream, clock):
        runs = self._runs.get(device)
        if not runs or stream is None:
            return super()._batch(device, stream, clock)
        # Same ordinary-run delegation as Tandem. In particular, don't group
        # launches across intervening cohorts: parameters can share storage.
        cohorts = self._cohorts[device]
        try:
            for ordinary, direct in runs:
                if ordinary is None:
                    _free_batch(device, stream, clock, *direct)
                else:
                    self._cohorts[device] = ordinary
                    super()._batch(device, stream, clock)
        finally:
            self._cohorts[device] = cohorts
