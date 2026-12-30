"""Production-readiness test suite for Gypsum 6."""
from __future__ import annotations

import copy
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from gypsum6 import Gypsum6


def test_isolated_package_import():
    repo = Path(__file__).resolve().parent.parent
    code = (
        "import sys, torch; "
        f"sys.path.insert(0, {str(repo)!r}); "
        "from gypsum6 import Gypsum6; "
        "p = torch.randn(32, 64, requires_grad=True); "
        "opt = Gypsum6([p], lr=0.009, weight_decay=0.01); "
        "(p.square().sum()).backward(); opt.step(); "
        "assert torch.isfinite(p).all(); print('ISOLATED_OK')"
    )
    out = subprocess.check_output([sys.executable, "-I", "-c", code], text=True)
    assert "ISOLATED_OK" in out


def test_checkpoint_state_dict_resumption():
    torch.manual_seed(123)
    m1 = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 16))
    m2 = copy.deepcopy(m1)
    opt1 = Gypsum6(m1.parameters(), lr=0.01, weight_decay=0.01)

    xs = [torch.randn(8, 32) for _ in range(10)]
    for x in xs[:5]:
        opt1.zero_grad(set_to_none=True)
        m1(x).square().mean().backward()
        opt1.step()

    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        torch.save({"model": m1.state_dict(), "opt": opt1.state_dict()}, f.name)
        ckpt = torch.load(f.name, map_location="cpu", weights_only=False)

    m2.load_state_dict(ckpt["model"])
    opt2 = Gypsum6(m2.parameters(), lr=0.01, weight_decay=0.01)
    opt2.load_state_dict(ckpt["opt"])

    for x in xs[5:]:
        for m, opt in ((m1, opt1), (m2, opt2)):
            opt.zero_grad(set_to_none=True)
            m(x).square().mean().backward()
            opt.step()

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6)


def test_edge_shapes_moe_unused_experts_and_add_param_group():
    torch.manual_seed(7)
    params = [
        nn.Parameter(torch.randn(17, 73)),          # ragged prime 2D
        nn.Parameter(torch.randn(5, 3, 3, 3)),      # 4D Conv2d-like
        nn.Parameter(torch.randn(19)),              # 1D vector
        nn.Parameter(torch.randn(8, 8)),            # unused expert / grad=None
        nn.Parameter(torch.randn(11, 29)),          # zero-token expert / zero grad
    ]
    opt = Gypsum6(params[:4], lr=0.009, weight_decay=0.01)
    opt.add_param_group({"params": [params[4]], "lr": 0.003, "weight_decay": 0.0})

    loss = params[0].square().sum() + params[1].square().sum() + params[2].square().sum()
    loss.backward()
    params[4].grad = torch.zeros_like(params[4])
    frozen_before = params[3].detach().clone()

    opt.step()
    assert torch.equal(params[3], frozen_before)
    for p in params:
        assert torch.isfinite(p).all()


def test_dynamic_lr_and_invalid_hyperparams():
    p = nn.Parameter(torch.randn(16, 32))
    opt = Gypsum6([p], lr=0.009, weight_decay=0.01)
    p.grad = torch.randn_like(p)
    opt.param_groups[0]["lr"] = 0.0045
    opt.step()
    assert torch.isfinite(p).all()

    opt.param_groups[0]["lr"] = -0.01
    with pytest.raises(ValueError):
        opt.step()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")
def test_gpu_mixed_precision_gradscaler_and_overhead_vs_adamw():
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    model = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)).to(device)
    opt = Gypsum6(model.parameters(), lr=0.009, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    x = torch.randn(32, 256, device=device)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        loss = model(x).square().mean()
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    for p in model.parameters():
        assert torch.isfinite(p).all()

    before = [p.detach().clone() for p in model.parameters()]
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        loss = model(x).square().mean()
    scaler.scale(loss).backward()
    model[0].weight.grad.fill_(float("inf"))
    scaler.step(opt)
    scaler.update()
    for p, b in zip(model.parameters(), before):
        assert torch.equal(p, b)

    def bench(opt_kind: str):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        weights = [nn.Parameter(torch.randn(2048, 2048, device=device, dtype=torch.float32)) for _ in range(16)]
        for w in weights:
            w.grad = torch.randn_like(w)
        if opt_kind == "gypsum6":
            o = Gypsum6(weights, lr=0.009, weight_decay=0.01)
        else:
            o = torch.optim.AdamW(weights, lr=0.003, weight_decay=0.01, fused=True)
        for _ in range(5):
            o.step()
        torch.cuda.synchronize()
        times = []
        for _ in range(25):
            t0 = time.perf_counter()
            o.step()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        return sorted(times)[len(times) // 2], peak_mb

    g6_ms, g6_mb = bench("gypsum6")
    aw_ms, aw_mb = bench("adamw")
    assert g6_mb <= aw_mb * 1.01, f"Gypsum6 VRAM {g6_mb:.1f} MiB > AdamW {aw_mb:.1f} MiB"
    assert g6_ms <= aw_ms * 1.25, f"Gypsum6 step {g6_ms:.3f} ms too slow vs AdamW {aw_ms:.3f} ms"
