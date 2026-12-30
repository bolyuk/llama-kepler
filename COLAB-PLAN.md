# Colab R&D Plan: Kepler-Friendly Weights & Compression for Qwen4-35B-A3B

Separate track for GPU-heavy offline / Colab work (budget: ~160 compute units available + ~200/month, ~13-20 h A100 or ~80 h L4 per 160 units).
Keep this separate from the lossless 2x Tesla K40 runtime queue in `PLAN.md`. Every item starts with a cheap **reconnaissance gate** before committing > 10 units.

## Phase 0 — Reconnaissance Gate Results (Colab L4, 6h 24m, 2026-12-30)

Archive: `kepler_night_2026-12-30.zip` (scripts `g/fit.py`, `g/rq.py`, `g/down.py`, `g/hc.py`, `g/hcd.py`, raw KLD, logs). All KLD/dNLL below are x10^-3.

1. **C2-Gate (`gate/up` layers 16-23, 64 docs) — GO (`FWHT-256 + Q4_0 b64` GPTQ); `down` layers 32-39 (`Q5_K`) — CLOSED:**
   - **Pure GPTQ (no QAT needed; QAT adds `< 1 %`) strictly beats `IQ4_XS` in BOTH quality and Kepler decode speed at `0 B` extra VRAM (`34 B / 64 = 136 B / 256 = 4.25 bpw`, identical to `IQ4_XS`):**
     - `FWHT-256 + Q4_0 b64`: frozen median `0.515` vs `0.616` (`-0.101 ± 0.019`), trimmed `2.66` vs `3.10` (`-0.44 ± 0.06`), dNLL `-4.7 ± 1.9`; **free routing** median `2.192` vs `2.386` (`-0.194 ± 0.045`), trimmed `19.01` vs `19.94` (`-0.94 ± 0.31`), **dNLL `-6.2 ± 2.7`**.
     - `FWHT-256 + Q4_0 b128`: free trimmed `19.74` vs `19.94` (ties `IQ4_XS` within noise; `-100 MiB/card`, secondary).
     - `LUT b64` / `FWHT+LUT b64` (fixed symmetric 8-entry table `12 38 63 90 120 153 195 255`): slightly lower KLD (`2.062 / 17.97` free), **but slower on Kepler `sm_35`** because non-linear LUT lookup still requires `PRMT + I2F` (32/clk bottleneck) or `2 PRMT + FADD + LOP.XOR`, whereas linear **`Q4_0 b64`** uses **1 `PRMT`/wt (`KG_NIB2F`), `0 I2F`, `0 dmin`**, half the scale loads of `Q4_K`, and `FWHT-256` on `x` (`2048` floats = 8 blocks of 256) is 8 warp shuffles (`~0.3-0.5 us/layer`, fused into `x` load).
   - **`down` layers 32-39 (`Q5_K`):** all 4-bit variants were ~2x worse KLD (`0.276-0.330` vs `0.137`, trimmed `1.23-1.45` vs `0.53`) -> **CLOSED** (keep `Q5_K`).
2. **C3-Gate (`hc_down` / `hc_up`, 80 sites) — PARKED (GO on spectrum, blocked on training):**
   - Weighted energy passes >= 95 % (`r=160` median `99.40 %`, mean-centered `95.8 %`; `r=128` `98.95 %` / `92.9 %`).
   - **Architecture note for K40:** must prune to `r` units (recomputing `up`), NOT SVD, because `SiLU` sits between `down` and `up` so SVD adds two extra matmuls.
   - **Blocker:** zero-shot KLD is 20-45x above noise (`5.56` vs `0.21` frozen, `13.3` vs `3.29` free at `r=160`); per-site local distillation (`44k` inputs, 600 steps) plateaus after 150 steps and removes only `27-30 %` (`4.07` frozen / `11.2` free). Unusable without full end-to-end PyTorch KL distillation of the 35B BF16 model on A100 -> **parked behind C2**.
3. **C4-Gate (`A17`, `|SiLU(gate)*up|` activation sparsity) — CLOSED:**
   - 20 % zeroing already exceeds the `0.005` threshold on JSON (`5.25` trimmed, `13.9` mean), and 20 % unstructured sparsity cannot speed up `down_exps` on Kepler (gather/divergence overhead > 20 %).
4. **C1 (`imatrix_kepler.gguf`, 609k multi-domain tokens) — DONE / no re-quant needed:**
   - `imatrix_unsloth.gguf_file` is still old (`47db5944…`). Custom `imatrix_kepler.gguf` (`389,231,776 B`, SHA-256 `c16d4f055f03910f76322527794587039301ceac2d84d9bcc023a26856dc58f8`, 632 entries; note NaN in `.stats` of 23 aux tensors so do not pass to `--target-bpw`) matches current `IQ4_XS` (`Δ trimmed KLD -0.03 ± 0.02` frozen, `-0.11 ± 0.19` free). Keep archived; no quality reason to re-quant `IQ4_XS`.

---

## Phase 1 — Active Next Plan (strict order)

| Step | Project | Where / Cost | Target & Stop Gate |
|---|---|---|---|
| **1. `C2-K40`** | **Cold-I-cache K40 microbench `bench_q40b64.cu`** (plus lossless `A53` `hc_site<3>` 1024-thread check on the same rig boot) | **gpu-rig** (~15-20 min, **0 Colab units**) | Compare `kx_glu<IQ4_XS>` vs `kx_glu<FWHT-256 + Q4_0 b64>` (with fused 8-step warp-shuffle FWHT-256 on `x`, `STACK:0 LOCAL:0`) on K40m & K40c (`NT=2/3`), plus quick `LUT b64` timing check. **GO to Step 2** if `24 layers` saves `>= 0.50 ms/round` (est. `0.55-0.95 ms/r` = `+2.0-3.5 t/s` decode + `+4-7 %` prefill, `0 MiB` extra VRAM). |
| **2. `C2-Colab`** | **Full 24-layer `IQ4_XS` `gate_exps` + `up_exps` GPTQ -> `FWHT-256 + Q4_0 b64`** | **Colab** (~3 h L4 ≈ 6 units, or ~45 min A100; scripts `g/fit.py`, `g/rq.py`) | Pure GPTQ (no QAT) on all 24 `IQ4_XS` layers (`down_exps` & `Q4_K`/`Q5_K` untouched). Verify full-model KLD/dNLL <= `IQ4_XS` on EN/RU/code/JSON + 32k/98k QA, export GGUF/weights. |
| **3. `C2-Runtime`** | **Kepler `Q4_0 b64 + FWHT-256` MoE kernels (`kx_glu`, `kepler_mmid_gemm`) + GGUF loader** | **gpu-rig** | All kernels `STACK:0 LOCAL:0`, `0 MiB` extra VRAM, `fulltest.sh` **17/17 PASS** + KLD/QA parity. |
| **Parked: `C3`** | **`hc_down`/`hc_up` `r=160/128` via full end-to-end PyTorch KL distillation** | **Colab A100** (~60-120 units) | Only revisit after `C2` (and only if a full PyTorch Qwen4-35B forward/backward KL loop is built; local per-site training is insufficient). |

## Closed on Colab (do not re-run)
- `R7` (`DFlash2` width 2-3): `p12 = 48.9 %` (< 50 % break-even), Russian `48 %` -> **CLOSED** (2026-12-29).
- `A12` (RTN `FWHT-256 + Q4_0 b64 / Q4_1 b128`): worse KLD than `IQ4_XS` -> **CLOSED** for RTN (superseded by **GPTQ `C2`** above).
- `R7b` (MTP `blk.40` retrain `A1 K=1`, `A2 K=2 1/0.25`, `B EAGLE-3 h2+h20+h37`): all trail deployed `headA1` (`2.397 tok/r`, `p12 = 59.6 %`) -> **CLOSED** (2026-12-30).
- `C2-down` (layers 32-39 `Q5_K` -> 4-bit): 2x worse KLD -> **CLOSED** (2026-12-30).
- `C4` (`A17`, 20 % activation sparsity): fails JSON KLD + unviable on Kepler -> **CLOSED** (2026-12-30).
- `C1` (custom `imatrix_kepler.gguf`): ties current `IQ4_XS` (`-0.03/-0.11`), no re-quant needed -> **DONE** (2026-12-30).
