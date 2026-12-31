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
| **1. `C2-K40`** | K40 speed gate | **gpu-rig, done 2026-12-30** | **GO only WITHOUT FWHT** (RESULTS, C2-K40). Server, real weights rounded to `Q4_0 b64`: round `24.8 -> 24.1 ms` (`NMAX=2`), `21.9 -> 21.5 ms` (`NMAX=1`), prompts unchanged. FWHT-256 on `x` costs 5-7 us per layer and round, which leaves ~0.3-0.4 ms: below the gate. LUT b64 decodes slower than `Q4_0`. |
| **2a. `C2-Colab` gate** | `Q4_0 b64` + GPTQ without FWHT, `gate/up` layers 16-23 | **Colab L4, done 2026-12-30** | **PASS**, small margin (RESULTS): median KLD 0.573 against 0.616 frozen, 2.311 against 2.382 free. |
| **2b. `C2-Colab` full** | the same for all 24 `IQ4_XS` layers (0-23), raw codes + scales as arrays | **Colab L4, done 2026-12-30** | **PASS** (RESULTS): median KLD 1.013 against 1.112 frozen, 5.524 against 5.895 free. JSON checked on the rig, equal. |
| **2c. `C2+`** | the same for `gate/up` of layers 24-39, now `Q4_K` | **Colab A100, done 2026-12-31: FAIL** | KLD worse with all 16 layers, JSON dNLL worse with the best four (RESULTS). `Q4_K` stays. |
| **3. `C2-Runtime`** | `Q4_0 b64` kernels + tensor type | **gpu-rig, done 2026-12-30 (0160), 17/17** | `STACK:0 LOCAL:0`, `0 MiB` extra VRAM, `fulltest.sh` 17/17 PASS + KLD/QA parity. New weights in production need the owner's word. |
| **Parked: `C3`** | **`hc_down`/`hc_up` `r=160/128` via full end-to-end PyTorch KL distillation** | **Colab A100** (~60-120 units) | Only revisit after `C2` (and only if a full PyTorch Qwen4-35B forward/backward KL loop is built; local per-site training is insufficient). |

### Task 2c in detail (done, FAIL)
1. Same method, tools and row format as 2b: `Q4_0 b64`, GPTQ, no FWHT, scales in F16, about half of them negative. Layers 24-39, `ffn_gate_exps` and `ffn_up_exps`.
2. Collect the Hessians with layers 0-23 already in the new format (the v2 files, in production since 2026-12-30).
3. Compare with the present file: layers 0-23 new in both, 24-39 `Q4_K` against `Q4_0 b64`; reference = 24-39 in F16. 64 documents, frozen and free routing, median / trimmed 99 % / mean KLD and dNLL.
4. **128 documents for JSON:** 2b left +25 +- 15 of dNLL there, 64 documents cannot settle it.
5. PASS: median and trimmed KLD not worse than `Q4_K` in both modes. If only some layers lose, report the error per layer: a mix of both formats is possible, the type is per tensor.
6. Output: one archive per layer with SHA-256 per tensor, as in 2b.

`down` of layers 0-23 (`Q4_0 b32`) comes only after a kernel has shown a gain on the K40s.

## Closed on Colab (do not re-run)
- `R7` (`DFlash2` width 2-3): `p12 = 48.9 %` (< 50 % break-even), Russian `48 %` -> **CLOSED** (2026-12-29).
- `A12` (RTN `FWHT-256 + Q4_0 b64 / Q4_1 b128`): worse KLD than `IQ4_XS` -> **CLOSED** for RTN (superseded by **GPTQ `C2`** above).
- `R7b` (MTP `blk.40` retrain `A1 K=1`, `A2 K=2 1/0.25`, `B EAGLE-3 h2+h20+h37`): all trail deployed `headA1` (`2.397 tok/r`, `p12 = 59.6 %`) -> **CLOSED** (2026-12-30).
- `C2+` (layers 24-39 `gate/up` `Q4_K` -> `Q4_0 b64`, GPTQ): worse KLD, and worse JSON dNLL with the best four layers -> **CLOSED** (2026-12-31).
- `C2-down` (layers 32-39 `Q5_K` -> 4-bit): 2x worse KLD -> **CLOSED** (2026-12-30).
- `C4` (`A17`, 20 % activation sparsity): fails JSON KLD + unviable on Kepler -> **CLOSED** (2026-12-30).
- `C1` (custom `imatrix_kepler.gguf`): ties current `IQ4_XS` (`-0.03/-0.11`), no re-quant needed -> **DONE** (2026-12-30).
