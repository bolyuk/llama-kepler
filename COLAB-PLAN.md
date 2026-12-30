# Colab R&D Plan: Kepler-Friendly Weights & Compression for Qwen4-35B-A3B

Separate track for GPU-heavy offline / Colab work (budget: ~160 compute units available + ~200/month, ~13-20 h A100 or ~80 h L4 per 160 units).
Keep this separate from the lossless 2x Tesla K40 runtime queue in `PLAN.md`. Every item starts with a cheap **reconnaissance gate** before committing > 10 units.

## Phase 0 — Cheap Reconnaissance Gate (~5-8 units, ~45-60 min on A100)
Run all three diagnostics first before committing budget to full training:

1. **C3-Gate: Activation-weighted SVD spectrum of `hc_down` / `hc_up` (40 layers x 2 sites = 80 sites, ~1-2 units)**
   - **Why:** All 80 `hc_down` (`8192x260`) + `hc_up` (`256x8192`) matrices total only **338M params (0.9 % of the model)**, yet consume **`~3.6 ms/round`** (within the `6.9 ms/round` total HC site budget) because they are mirrored on both GPUs in `q8_0`. Halving rank `256 -> 128` has a ceiling of **`~-1.8 ms/round` (`+6-8 t/s`)** + `+180 MiB` VRAM/card.
   - **Check:** Collect calibration activations `X` (256-512 sequences of code + JSON + RU + EN), compute activation-weighted SVD (*SVD-LLM* whitening) of each `hc_down`/`hc_up` pair, and log cumulative energy + zero-shot KLD at ranks `r = 224, 192, 160, 128`.
   - **Stop / Go:**
     - **GO to C3** if >= 95 % weighted energy fits in `r <= 160` (or `<= 128`) and zero-shot perplexity stays finite (recoverable by distillation).
     - **CLOSE** immediately if singular values are flat across all 256 dimensions.

2. **C2-Gate: Layer-wise GPTQ + block-wise QAT on 8 MoE layers (`gate/up 16-23`, ~3-5 units)**
   - **Why:** In `A12` (2026-12-29), naive RTN `FWHT-256 + Q4_0 (b64)` lost to `IQ4_XS` by only **`+0.09e-3` median KLD**. Hessian-aware **GPTQ + short block-wise SGD** (`min ||W X - Q(W) X||^2`, PV-Tuning / QuaRot+GPTQ style, 1 layer = ~1.5 GB BF16 in GPU at a time) can close or beat that gap.
   - **Formats to test (Kepler `PRMT`-native, zero `I2F`):**
     - `FWHT-256 + Q4_0 (b64)` and `FWHT-256 + Q4_0 (b128)` (`~1.3 insns/wt` vs `4.2` for `IQ4_XS`).
     - **Per-layer learned symmetric `sign + 3-bit LUT`** (`{±m0..±m7}` packed into 2 x 32-bit regs = `1 PRMT + 1 LOP.XOR`, `4.25 bpw`, **`0 MiB` extra VRAM**).
   - **Stop / Go:** Evaluate paired median KLD, 99%-trimmed KLD, and ΔNLL vs `IQ4_XS` under both frozen and free routing on EN/RU/code/JSON. **GO to C2** only if median KLD `<= IQ4_XS` (delta `<= 0`) AND ΔNLL does not degrade.

3. **C4-Gate (`A17`): `SiLU(gate) * up` activation sparsity distribution (~0.5 unit)**
   - **Check:** Zero bottom `10 % / 20 % / 30 %` of `|SiLU(gate) * up|` across all 40 layers on EN/RU/code; log paired median KLD & ΔNLL.
   - **Stop / Go:** Close immediately if KLD `> 0.005` at 20 % (expected, by analogy with SER).

---

## Phase 1 — Full Projects (only after Phase 0 gate passes)

| ID | Project | Colab budget | K40 expected impact | Risk / Notes |
|---|---|---|---|---|
| **C1 (`B-UD35`)** | **Custom Dynamic v3.5-style `imatrix` + requant BF16 -> `Mix-33G`** | **~5-15 units** (1-2 h A100 or L4) | **0 new kernels, 0 speed/VRAM penalty**; better agentic code/JSON/RU + ~10-20 % shorter redundant thinking | **Zero risk.** Wait for official Unsloth v3.5 imatrix, OR build our own multi-domain calibration corpus (agentic code, JSON, thinking, RU, EN) right away. |
| **C2** | **Full 40-layer GPTQ + block-wise QAT MoE experts (`PRMT`-native `Q4_0` or learned `sign+3b LUT`)** | **~30-50 units** (3-5 h A100) | **`-0.8..-1.2 ms/round` (`+3-5 t/s`)** across all contexts; optionally **`+260 MiB VRAM/card`** if `Q5_K down` also moves to 4-bit | Requires writing/porting the matched Kepler MoE GEMV kernel (simple `1 PRMT + FMA` loop). Only start if C2-Gate beats `IQ4_XS`. |
| **C3** | **`hc_down` / `hc_up` rank compression (`256 -> 128` or `160`) via `SVD-LLM` + end-to-end KL distillation** | **~60-120 units** (6-12 h A100 80 GB, 20-50M tokens, only 170M HC params trainable, rest frozen) | **`-1.4..-1.8 ms/round` (`+5-8 t/s`)** + **`+180 MiB VRAM/card`** | **High R&D risk** (residual stream sensitivity on long-context & code). Requires strict full-suite eval (32k/98k QA, code, math, RU, EN) + updating `hc_site` kernel `R=128/160`. Only start if C3-Gate shows compressible spectrum. |

## Already Closed on Colab (do not re-run)
- `R7` (`DFlash2` width 2-3): `p12 = 48.9 %` (< 50 % break-even), Russian `48 %` -> **CLOSED** (2026-12-29).
- `A12` (RTN `FWHT-256 + Q4_0 b64 / Q4_1 b128`): worse KLD than `IQ4_XS` -> **CLOSED** for RTN (re-opened only as Hessian/QAT in `C2-Gate`).
- `R7b` (MTP `blk.40` retrain `A1 K=1`, `A2 K=2 1/0.25`, `B EAGLE-3 h2+h20+h37`): all trail already-deployed working **`headA1` (`2.397 tok/r`, `p12 = 59.6 %`)** -> **CLOSED** (2026-12-30).
