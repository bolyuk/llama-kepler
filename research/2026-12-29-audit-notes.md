# Verification of the 2026-12-29 Audit (`2026-12-29-audit-qwen4-k40.pdf`, state 0147)

Cross-checked against the `0147` codebase and direct K40m/K40c hardware measurements on 2026-12-29.

## 1. Confirmed, verified & deployed lossless wins (2026-12-29, `BIG=2 NMAX=2 fulltest.sh` 17/17 PASS)

| Priority | Item | Code / hardware verification | Measured impact (100 % bit-exact SHA-256) | Status |
|---|---|---|---|---|
| **A42 (#1, 400k)** | **45/55 sharded QSA indexer (`T=3` + multi-block `float4` top-k + 4 KB/tok pinned-RAM merge)** | Landed in `patches/0149-*` (`kepler-qsa.cu` + `top-k.cu`, all kernels `STACK:0 LOCAL:0`, guarded by `ggml_cuda_has_2gpu_ar()`). Standalone 2-GPU unit test: `0 / 61,440` mismatches. `bench_topk_mb.cu` `1.23 -> 0.79-0.82 ms`; `bench_qsa_idx.cu` K40m 380k `T=3`: `4.07 -> 1.57 ms` (`-2.51 ms`). | **386k steady: `60.82 -> 65.28 t/s` (`+7.3 %`, `-1.98 ms/round`)** with `0148`; **`fulltest.sh` 380k decode: `66.3 t/s`** (was `62.0`); **100k: `74.10 -> 74.54 t/s`** (`warm +12.1 %`); `+2 MiB` VRAM | **Deployed (`0149`)** |
| **A43 (#6, short ctx)** | **Merged CUDA graphs with short prologue (`KG_GRAPH_MERGE=8`, `KG_GRAPH_FIRST=1`, exact `total_weight`, small-first LRU, capture-both-before-launch)** | Landed in `patches/0148-*`. Fixed startup skew (`KG_GRAPH_FIRST=1`), ping-pong eviction in `draftlog` (exact `total_weight` + small-first LRU -> 8.8x fewer evictions `24990 -> 2838`), and capture-time spin-wait (instantiate both GPUs before launch). | **`head_test`: `79.00 -> 79.54 t/s` (`+0.68 %`, 6/6 faster, `-1 MiB` VRAM)**; **`draftlog` 10-text mean: `85.15 -> 85.96 t/s` (`+0.95 %`, 10/10 faster/tied)** | **Deployed (`0148`)** |

## 2. Refuted / closed by hardware measurement (2026-12-29)

| Report claim | Measured result on 2×K40 (`0147`) | Status |
|---|---|---|
| **Priority #3:** Raise `MAX_GRAPH_CACHE` `6 -> 12` & `alloc_buffer` `n_stc_slots` `2 -> 12` | Instrumented `ggml-backend-meta.cpp` (`ab_step12.sh`): `hits=3434, rebuilds=166, epoch_evict=0` **identical** for `(6,2)` and `(12,12)`. Zero evictions occur; `(12,12)` cost `+49 MiB VRAM` and `-0.3%` (`78.88 -> 78.67 t/s`). | **Closed** |
| **Priority #5 (A5):** Expert deduplication (`smem` `x`, `half2`, or register pair-dedup) | `smem` (`LDS.128`) & `__ldg` (`LDG.128`) are `1.5–2.25x` slower (`q4_K down 49.0 -> 110.5 us`); `kx8` `1.5–2.3x` slower; `half2` spills. Register pair-dedup (`kx_glu_pair<0,10>`, 96 regs, 0 spills, `0110` I2F, `rel 0.0e+00`) beat prod by `-7.5%/-15.8%` at `NT=3` on synthetic IDs (`35%` overlap), but E2E `llama-server` (`NMAX=2`) tied (`base 79.00` vs `xpair_1 79.10` / `xpair_2 79.15 t/s`, identical hashes) due to lower real overlap (~15–20%) and 60% 1-draft rounds. | **Closed at `NMAX=2`** |
| **Priority #8:** Compress GDN decode kernel `< 8 KiB` I-cache | `codesize.py` on `0147`: `gated_delta_net_cuda<128,false,false,true,4,true>` is `8,448 B` (only 256 B over 8 KiB; `constexpr bool al = prologue` already stripped the unaligned path). Low leverage vs `k_top_k_sampled` (`30,848 B`). | **Low priority / closed** |
| `KG_AR_FMT=1` (FP16 AR wire) at 400k `NMAX=2` | `rt_ab.sh` (40 prompts + 6 `head_test`): `85.41 -> 83.11 t/s` (**`-2.7%` slower**), `head_test 78.59 -> 76.23 t/s` (`-3.0%`, acc `73.4 -> 72.3%`); breaks `hc_site` F32 fusion. | **Closed** |
| `KG_GRAPH_MAX_INST=400` vs `200` at 400k `NMAX=2` | `rt_ab.sh`: `85.41 -> 85.56 t/s` (`+0.17%`, noise), `head_test 78.59 -> 78.85 t/s`, cost `+123 MiB VRAM` (`11960 -> 12083`). | **Closed (keep 200)** |
| `cuBLAS` K-split on `2048x1024x2048` | `cublas_diag.cu` on clean idle GPUs: `NN` K40m `2.641 ms` vs K40c `2.764 ms` (`4.6%`, not `19%`); `pad +16` and `2xN/2` split are slower. | **Closed** |
| **Report closes directly** | `Sign+3b LUT` (worse than `FWHT+Q4_0`), `IQ3_S` kernel (`3.91` insns/wt, slower than `IQ4_XS` — also closes `UD v3.5 Q3_K_XL`), `DFlash2` width 8, `conv1d+GDN`, `hc_site<3>+router`, `qsa-glue`, `RetroInferV2`, naive `KV-prefetch`. | **Closed** |

## 3. Colab / owner quality gate (Part B, finalized 2026-12-29)
- **A44 (#2, 400k):** **CLOSED for speed** — `bench_qsa_idx.cu` @ 380k `T=2` measured `INT8` (`132 B/key`) at `197.5 us` vs `F16` `184.6 us` (`-7 %` slower on Kepler due to `I2F`).
- **R7 (`DFlash2`):** **CLOSED (Colab L4)** — with upstream fixes (`6d44fea7e`, `e24105dc9`), `p12 = 48.9 %` at `n_draft=2` (`45.9 %` at `n_draft=3`), trails `v3` `56.8 %` (`2.18` vs `2.36` tok/round; Russian `48 %` vs `72 %`).
- **A12 (`FWHT-256`):** **CLOSED (Colab L4)** — worse median and trimmed KLD than `IQ4_XS` under both frozen and free routing (`Q4_0 b64` `+0.09/+0.54`, `Q4_1 b128` `+0.12/+0.71` x1e-3).
- **A9 (`K=q8_0, V=q4_0`):** **GO (Colab L4)** — **95/96** on 32k+98k QA (`q8/q8` 92/96, zero regressions; median KLD `+0.13±0.05`, dNLL `+1.2±0.3` x1e-3; `V=q5_0` 93/96 backup). Must keep KV Hadamard rotation ON. Next: port `V=q4_0` into `kvtier` + `0122`/`0123` (`+31 %` hot VRAM slots, `-1.1 GiB` RAM at 400k) and verify 380k quality & K40 speed.
- **B-UD35:** `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` audited via GGUF headers (2026-12-29): `UD-Q4_K_XL` (v3.5) is `23.37 GiB` (OOM on 2×K40); `UD-Q4_K_M` (`22.04 GiB`, `lm_head=Q8_0`) & `UD-IQ4_XS` (`19.11 GiB`) are still v3.1; `UD-Q3_K_XL` (v3.5) has `48x IQ3_S` (no Kepler kernel, slower). Confirmed no Unsloth v3.5 imatrix published yet.
