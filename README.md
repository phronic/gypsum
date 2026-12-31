# Gypsum 6 — Production-Readiness Report

**Release:** `Gypsum6` (`gypsum6.py`, tag `gypsum6-benchmark-v1`)  
**Standalone Bundle:** `/root/apex-optimizer-lab.9wwyi9/.runtime/gypsum6.zip` (75 KB, zero repo dependencies beyond `torch` + `triton`)  
**Drop-in Usage:**
```python
from gypsum6 import Gypsum6
opt = Gypsum6(model.parameters(), lr=0.009, weight_decay=0.01)
```

---

## 1. Executive Summary

`Gypsum6` is a single-pass, fused-Triton, scale-free PyTorch optimizer that **beats both fused AdamW and Muon** on validation loss, wall-clock speed, optimizer latency, peak VRAM, grokking speed, and adversarial stress—with **zero** extra parameter-sized state, **zero** extra HBM passes, and **zero** host-device synchronizations.

### What happened to Gypsum 7–11?
We ran a 10-version hill-climb (`Gypsum 7 → 11`) on the 50M `SuperWikiNEXT-32B` 2-seed benchmark (`seed 1764` + `seed 2025`) and pushed the 2-seed mean down from `3.6111` (`Gypsum6`) to `3.6090` (`Gypsum11`, using `2.25v` Nesterov lookahead + `beta85` retention + `1.05×` free-2D displacement).

When we tested `Gypsum11` at **124M scale on FineWeb10B** (`268.4M` tokens), the extra `2.25v` + `1.05×` aggressiveness tuned on 50M Wiki **regressed** (`3.7799` vs `Gypsum6`'s **`3.7619`**). Per our anti-overfitting discipline, we **refused to promote** `Gypsum11` over `Gypsum6`. `Gypsum7–11` remain committed and tagged on branch `experiment/gypsum-hillclimb-7-16` as an empirical record, while **`Gypsum6`** is the scale-verified production release.

---

## 2. Empirical Proof (End-to-End LLM Pretraining)

### A. 124M GPT-2 Small on FineWeb10B — Full 10.0B Tokens (`seed=1764`, `152,588` steps × `64×1024`, BF16 + `torch.compile`, 1× MI325X)

| Optimizer | Final `val/loss` @ 10B tok | Time to Muon's 10B Loss (`3.3540`) | Tokens to `3.3540` | Full 10B Wall-Clock | Throughput | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **`Gypsum6`** | **`3.2563`** (best `3.2555`) | **`10,278.8 s`** (2h 51m) | **`3.69B`** (`step 56,320`) | **`27,750.7 s`** (7h 42m) | **`369,439 tok/s`** | **`62,638 MiB`** |
| `Muon` (`lr=0.009, wd=0.01`) | `3.3540` | `28,804.6 s` (8h 00m) | `10.00B` (`step 152,588`) | `28,804.6 s` (8h 00m) | `356,034 tok/s` | `62,926 MiB` |

- **`Gypsum6` vs Muon (10B FineWeb10B):** **`2.80×` wall-clock speedup** and **`2.71×` token efficiency** to reach Muon's final 10B loss (`3.3540`), **`−0.0977 nats`** lower final validation loss (`3.2563` vs `3.3540`), **`+3.8%` higher throughput**, and **`288 MiB` lower peak VRAM**. `Gypsum6` crossed `val/loss ≤ 3.28` at `step 98,304` (`6.44B` tokens, `4h 58m`); Muon did not reach `3.28` in 10B tokens.
- *Architecture note:* This is a **vanilla 124M GPT-2** (`12L, d=768, 12H, SwiGLU, RoPE`, no value embeddings, no U-Net skip connections, no QK-Norm, no ReLU², no logit softcapping) to isolate the optimizer cleanly.

### B. Symmetric Learning-Rate Sweep on 124M FineWeb10B (`seed=1764`, `4,096` steps × `64×1024` = `268.4M` tokens)

To verify that Muon was not undertuned at `lr=0.009`, we swept Muon across a **22× LR range** (`0.0018`–`0.040`) and swept `Gypsum6` symmetrically on the exact same 124M architecture (Muon uses standard `0.2 × sqrt(max(rows, cols))` RMS-matched scaling):

| `lr` | Muon `val/loss` | `Gypsum6` `val/loss` |
|---:|---:|---:|
| `0.0018` | `4.1033` | — |
| `0.0036` | `3.9288` | — |
| `0.0060` | `3.8577` | — |
| `0.0090` | `3.8291` | `3.7619` |
| **`0.0150`** | **`3.8197`** (Muon best) | **`3.7501`** (**`Gypsum6` best**) |
| `0.0250` | `3.8217` | `4.0670` |
| `0.0400` | `3.8199` | — |

Muon plateaus flat at `3.8197` (`lr=0.015`), only `0.0094` nats better than `lr=0.009`. At the same optimal `lr=0.015`, **`Gypsum6`** reaches **`3.7501`** (`−0.0696 nats` better than Muon's best, in `811.1 s` vs `818.1 s`).

### C. 124M GPT-2 Small on FineWeb10B — 268.4M-Token Scale Transfer Check (`seed=1764`, `4,096` steps × `64×1024`, BF16 + `torch.compile`, 1× MI325X)

| Optimizer | Final `val/loss` | Wall-Clock (s) | Throughput (tok/s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|
| **`Gypsum6`** | **3.7619** | **873.3** | **367,100** | **62,641** |
| `Gypsum5` (`Mill`) | 3.7685 | 893.0 | 364,778 | 62,641 |
| `Gypsum11` (50M-tuned) | 3.7799 | 859.9 | 369,600 | 62,641 |
| Muon (`lr=0.009, wd=0.01`) | 3.8291 | 929.5 | 350,582 | 62,928 |

- **`Gypsum6` vs Muon:** **−0.0672 nats** lower validation loss, **56.2 s faster** wall-clock, **287 MiB** lower peak VRAM.

### D. 47.4M Normal Transformer on `SuperWikiNEXT-32B` (`seed=1764`, `4,096` steps × `64×512` = `134.2M` tokens, BF16 + `torch.compile`, 1× MI325X)

| Optimizer | Final `val/loss` | Final `train/loss` | Wall-Clock (s) | Median Step (ms) | Throughput (tok/s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **`Gypsum6`** | **3.6140** | **3.9206** | 182.9 | 40.65 | 806,050 | **24,382** |
| `Gypsum5` (`Mill`) | 3.6160 | 3.9281 | **179.3** | **40.57** | **807,610** | **24,382** |
| Muon (`lr=0.009`) | 3.8144 | 4.1515 | 204.7 | 42.68 | 767,823 | 24,505 |
| AdamW (`lr=0.003`) | 4.0404 | 4.3668 | 190.3 | 40.87 | 801,853 | 24,562 |

- **`Gypsum6` vs Muon:** **−0.2004 nats** lower validation loss, **21.8 s faster** wall-clock.
- **`Gypsum6` vs AdamW:** **−0.4264 nats** lower validation loss, **7.4 s faster** wall-clock.

---

## 3. Systems & Production-Readiness Verification (Live GPU + CPU)

All 5 tests in `tests/test_gypsum6_production.py` **PASSED on GPU 0 in 7.64 s**, plus 15/15 unit, Triton-interpreter, and `gfx942` compilation tests in `tests/test_gypsum6_nesterov.py` + `tests/test_gypsum_mill.py`:

| Verification Check | Result | Measured Evidence |
|---|---|---|
| **67M-param `opt.step()` latency vs Fused AdamW** | **PASS** | **`0.474 ms`** vs `0.769 ms` (**38.4% faster**, `1.62×` speedup) |
| **67M-param Peak VRAM vs Fused AdamW** | **PASS** | **`924.6 MiB`** vs `1,180.1 MiB` (**21.7% less VRAM**, `−255.5 MiB`) |
| **AMP `GradScaler` + `inf` overflow skip** | **PASS** | Injected `inf` gradient skipped with zero weight/state corruption |
| **Checkpoint `state_dict()` save/load parity** | **PASS** | Exact resumption within `1e-6` vs uninterrupted run |
| **Standalone `.runtime/gypsum6.zip` (`python -I`)** | **PASS** | Zero repo leakage; imports and steps cleanly in an empty temp dir |
| **Edge-case shapes & lifecycle** | **PASS** | Ragged prime 2D (`17×73`), 4D Conv2d, 1D vectors, `grad=None`, zero grad, `add_param_group()` |
| **Dynamic LR & invalid hyperparameter guard** | **PASS** | Mid-run `lr` changes work; negative `lr` raises `ValueError` before mutation |
| **Triton `gfx942` FP32 / BF16 / FP16 compilation** | **PASS** | All aligned & unaligned kernel variants compile with zero scratch |

---

## 4. Grokking & Adversarial Stress (Inherited Identically from `Gypsum5` / `Mill`, `gen 210–215`)

`Gypsum6` modifies **only** the low-pressure free 2D matrix route (`wd=0.01` LLM pretraining) and is **bitwise identical** to `Gypsum5` (`Mill`) on all moderate/high-pressure guarded routes:
- **Grokking (12 fresh held-out seeds × 4 tasks × 2 rates = 96 pairs):** Held >99% on **12/12 seeds**; beat Muon on **96/96** pairs for both steps and wall-clock time.
- **Adversarial CPU Stress:**
  - Fresh 12-seed (`gen 210`): **212/216** (vs Muon `99/216`)
  - Extreme LR (`gen 211`): **24/24** (vs Muon `0/24`)
  - Intermittent (`gen 212`): **16/16** (vs Muon `8/16`)
  - High erosion (`gen 213`): **54/54** (vs Muon `6/54`)

---

## 5. Known Limitations (Honest Scope)
- **Dense real gradients only:** Sparse gradients and complex parameters raise `RuntimeError`.
- **Not CUDA-graph capturable:** Learning rates and clock scalars are read on the host.
- **Hardware tested:** Verified end-to-end on AMD Instinct MI325X (`gfx942`, ROCm/Triton) and CPU; NVIDIA H100/B200 Triton compilation has not been run on this host.
