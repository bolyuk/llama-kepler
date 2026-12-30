# To test (state 0151, 2026-12-29)

How to check each open idea. The order of work is in PLAN.md; a confirmed item moves there or to DONE.md, numbers go to RESULTS.md. Checked and closed claims: `research/closed-claims.md`; 2026-12-29 audit breakdown: `research/2026-12-29-audit-notes.md`; post-0151 research & Colab A100 MTP pilot: `research/2026-12-29-post-0151-research.md`.
Numbers are `measured` (RESULTS) or `est.` (calculated, not run). Each new path sits behind an env switch.

## Open lossless items (`PLAN.md` A50-A53, A46-A48)
- **A50 — `kepler-kvtier.cu` write-allocate + parallel `K+V` `kt_fill<144>` + `__umulhi` `% n_set` + sink pin — DONE (`0152`, 2026-12-30):**
  - Landed in `patches/0152-cuda-Kepler-KV-tier-write-allocate-parallel-K-V-fill.patch` (`STACK:0 LOCAL:0`, `0 MiB` extra VRAM, 100 % bit-exact): `head_test` `77.38/77.37 -> 77.73 t/s` (6/6 faster), `T=0` `82.69/82.63 -> 82.85`, `T=0.7` `77.69/77.78 -> 78.04 t/s` (6/6 faster).
- **A51 — Target & draft `lm_head` fast rescore (`kgs2_rescore_st<4,3>`) — DONE (`0154`, 2026-12-30):**
  - Landed in `patches/0154-cuda-vectorized-persistent-PRMT-Q6_K-rescore-for-Kep.patch` (`REG:159 STACK:0 LOCAL:0`, 8B smem banks, 18/18 bit-exact hashes): `bench_a51` `-240/-359 us` (`NC=2/3`), `head_test` `78.38 -> 79.19 t/s` (`+1.04 %`), `T=0` `84.66 -> 85.39 t/s`, `T=0.7` `79.20 -> 79.76 t/s` (`KG_TSK_GLOB=512` tested opt-in, within `0.07 t/s` of exact `1920`, kept default `0`).
- **A52 — `k_qsa_merge` (`0149`) PCIe reduction (`est. -0.15..-0.30 ms/r` at 100k-400k, 100 % bit-exact):**
  - 8B `uint2 {col, val}`, read peer-only over PCIe (keep own half in local VRAM), fold `k_qsa_sync` into `k_qsa_merge`. Gate: 0/61,440 mismatches in `test_qsa_2gpu.cu`, bit-exact 380k A/B.
- **A53 — `kepler_hc_site_q8r<3>` 1024-thread block + shrink `hc_site<2,2,true>` code size (`14.8 -> ~8-10 KB`):**
  - First gate: cold-I-cache microbench (`sitephase` / `cold.cuh`) on K40m & K40c, 0 spills, bit-exact.
- **A54 — Deep-chat short turns (`n = 5..80` tokens) without `kt_forget` / full-layer PCIe copy (`est. -0.5..-0.7 s`/turn at 380k):**
  - First gate: time a 15-token user turn + first 64 decode tokens at 100k and 380k (`turnfix.py` style). Then process `n = 5..64` in chunks of `4` through `kt_lookup`/`kt_fill` (no `kt_forget`, hot table stays warm!). Gate: bit-exact text, clear latency win on 15-64 tok turns at 100k & 380k.
- **A55 — Keep `decode_cache` across requests (`0067` workaround, `est. -0.1 s`/request):**
  - First gate: build new graph alongside cached graph instead of clearing `decode_cache`, diff tensors/nodes/metadata to pinpoint what `can_reuse` missed in `0067`. Never remove the clear without fixing the root cause.
- **A46 — HISA 2-level F16 QSA indexer (`arXiv:2603.28458`, `est. -0.4..-0.8 ms/r` post-0149 on 380k-400k):**
  - First gate (offline/rig dump): measure top-512 recall of `B=16` super-pools (`+16.4 MiB`, top-512 super-pools -> F16 fine scan over `8192` pools) on real 380k QSA keys. Require `>= 99.5 %` recall (or exact Canopy `[min, max]` bound `+32.8 MiB`, `arXiv:2612.21620`). Plan B if recall < 99.5 %: 2-bit LSH `popc` + F16 rescore (`Twindex`, `arXiv:2611.25078`, `est. -0.90..-1.40 ms/r`).
  - Kernel gate: `bench_qsa_idx.cu` at 380k `T=2/3`, `STACK:0 LOCAL:0`, `>= 1.0 ms` saved across 10 layers; then 380k multi-needle + `fulltest.sh`.
- **A47 — 2-bit Frequency-Protected 4-way eviction + ECHO intra-layer UVA prefetch (`est. -0.50..-1.10 ms/r` on 380k-400k):**
  - First gate: instrument `kepler-kvtier.cu` at 380k (`longtest.py`) to log cold-miss rate and how often attention sinks (`0..63`) get evicted. Stop if cold misses account for `< 0.4 ms/r`.
  - Implementation: 2-bit freq/second-chance metadata in existing host/tag slots (`0 B` VRAM, pin sinks `0..63`), plus async intra-layer UVA prefetch (`ECHO`, OSDI 2026) overlapping `kt_fill` with `kepler_qsa_dec`. Gate: bit-exact output, `>= 0.4 ms/r` saved at 380k.
- **A48 — Post-draft2 abort-to-T2 gate — DONE (`0153`, 2026-12-30):**
  - Landed in `patches/0153-speculative-post-draft2-abort-to-T2-gate-KG_MTP_EVIC.patch` (`KG_MTP_EVICT_P2=0.55`, `adapt=0.60/0.50`, pre-accept check, 6/6 deterministic): `head_test` `77.38 -> 78.26 t/s`, `T=0` 12p `82.66 -> 84.25 t/s` (`+1.92 %`), `T=0.7` 6p `77.73 -> 78.59 t/s` (`+1.10 %`).
- **A49 — `0x4B000000` (`PRMT+FADD`) for `Q4_K`/`Q5_K` MoE expert layers + 8-byte smem banks — CLOSED (2026-12-30):**
  - Cold-I-cache microbench (`bench_a49_fast.cu`, K40m & K40c, `NT=2/3`, 0 spills): all 32 `Q4_K`/`Q5_K` weights already use `KG_NIB2F` (`PRMT`); moving the 4 `I2F` scales to `0x4B000000` slowed K40m `Q4_K GLU` by `+6.1/+6.2 %` (`+4.10/+5.92 us`); best hybrid saves `<= 0.03-0.05 ms/r` (< `0.15 ms` gate); 8B smem banks neutral. Closed.

## GPU-streamed `mmproj` reusing `kepler-kvtier` VRAM table (A45, lossless — **done, 0151**)
- Landed & deployed as `patches/0151-cuda-mtmd-GPU-streamed-mmproj-weights-in-pinned-RAM-.patch` (`KG_MMPROJ_TIER=1`, `KG_KV_SLOT_MIB=250`): `512x384` `12.2 -> 1.9-2.4 s` (`5-6x`), `1600x1200` `69.8 -> 6.9-8.0 s` (`9-10x`), `BIG=2 NMAX=2 CTV=q4_0 SLOT_MIB=250 MMTIER=1 fulltest.sh` **17/17 PASS** (`31m46s`, `12069 MiB`, `76 C`).

## 400k QSA speedup: 45/55 sharded indexer + multi-block `float4` top-k (A42, lossless — **done, 0149**)
- Landed & deployed as `patches/0149-cuda-45-55-sharded-QSA-decode-indexer-dedicated-T-3-.patch` (`STACK:0 LOCAL:0`, guarded by `ggml_cuda_has_2gpu_ar()`): 386k steady `60.82 -> 65.28 t/s` (`+7.3 %`, `-1.98 ms/round`), `BIG=2 NMAX=2 fulltest.sh` 380k decode `66.3 t/s` (17/17 PASS), 100 % bit-exact.

## Merged CUDA graphs with short prologue (A43, lossless — **done, 0148**)
- Landed & deployed as `patches/0148-cuda-merged-CUDA-graphs-with-short-prologue-exact-we.patch` (`KG_GRAPH_MERGE=8`, `KG_GRAPH_FIRST=1`, exact `total_weight`, small-first LRU, capture-both-before-launch): `head_test` `79.00 -> 79.54 t/s` (`+0.68 %`, `-1 MiB` VRAM), `draftlog` 10-text mean `85.15 -> 85.96 t/s` (`+0.95 %`, 8.8x fewer graph evictions), 100 % bit-exact.

## Two drafts per round (A34, built in 0137)
- Two drafts pay when `p12 > 0.28 x (1 + p1)`, `p1` = first draft accepted, `p12` = both. The rule in 0137: `p1 x EMA(accept) > 0.70`, 0.60 while the last round had two.
- **Cost of a change of the length:** `bench/ab252.sh` logs the time before the draft, in it and in the verification, grouped by the round before. If a certain width or number of catch-up rows is slow, look for graphs that are rebuilt or run eagerly there. Stop if the difference is below 1 ms per change.
- Fuse the MoE router into `kepler_hc_site_q8r<3>` (`0115` did it for 2 tokens only; est. -0.20 ms per 3-token round). Limit: -0.1 ms measured, same texts.
- Stock head back in place: `bench/mtp-tail.py restore`.

## Context of 256k, then 400k (A15; q8_0 K/V in VRAM + pinned RAM, owner approved)
- **Host RAM, 16 GB in total (est.):**

| item | size | note |
|---|---|---|
| pinned K/V, write-through | <= 4.6 GiB at 400k, <= 2.9 GiB at 256k | 544 bytes per cell, layer and card; 10 target layers + 1 of the draft head |
| `--cache-ram` | 512 with `--cache-disk DIR --cache-disk-max-size 20480`; 0 without a disk cache | default 8192. With 0135/0136 a switch to another chat takes 3-5 s instead of a full prompt. The files are the chats in plain text, 0.7-1.3 GiB each |
| context checkpoints | `--ctx-checkpoints 4`, ~280 MiB | ~70 MiB each (measured), 32 by default = ~2.2 GiB. **Cost:** fewer points to go back to when an old turn is edited |
| the rest: OS, `mmproj`, page cache of the 10.7 GiB n-gram table | ~10 GiB | keep the table on mmap |

  Both limits go in **only together with the large context**, not into the 100k setup.
- **VRAM per card:** at 100k K/V 531 + indexer 65 + draft K/V 60 = 656 MiB, 118 MiB free at the peak (measured). At 400k indexer ~287 + hot K/V ~400-427 (~68-73k tokens, all 11 layers) = ~687-714 MiB (est.).
- **Prefill scratch:** F32 scores + F16 `pool_mask` = 6 bytes per query and pool, ~150 MiB at 100k, ~600 MiB at 400k with `-ub 1024` (est.). Slice **both** to <= 256 queries (the mask is an input built on the host), or compute the mask in the kernel.
- **Write-through, no eviction:** every new cell goes to RAM at once, VRAM is a read cache. ~+0.8 GiB RAM, ~6 MB per card and 1024 prompt tokens (~1.1 ms, est.). A rollback past the hot tail then loses nothing.
- **Draft context: no 16k cap.** The window (first 1024 + last 4096 tokens) only trims when the window of a new prompt starts past the end of the draft cache (`in_window()` in `common/speculative.cpp`); otherwise every token is stored, so a long answer
  or several short turns grow past 16k. Its layer goes through the same RAM tier as the others (at full size in VRAM: ~210 MiB per card at 400k). A cap needs eviction in the draft cache first.
- **Top-k limit `ncols <= 65536`:** `kpool_pad(n) = max(64, GGML_PAD(n + 1, 64))`, so up to 65535 pools fit. **256k needs no change with `-c 261888`** (a multiple of 256; 262144 pads to 65600 and falls back to the slower `top_k_radix_cuda`, no error).
  400k has 102400 pools: raise the limit, or two parts and a merge.
- **Speed at 400k (est.):** 24.7 ms per round at 98k (measured before 0128) + ~1.7 indexer + ~1.0-1.4 top-k + ~1.0-3.8 K/V reads from RAM (`bench/pinkv.cu`, not measured next to the AllReduces) = 28.4-31.6 ms, **~55-61 t/s**. A full 400k prompt: ~16-20 min.
- **Steps, each with a stop criterion:**
  - 2.0. Task benchmark (R5) at 32k and 98k: **done**, 35 of 36 right. Upstream `--kv-offload-dir` (U1) may give the same answer for 256k / 400k without own kernels.
  - 2a. Age of the selected cells: **done** (RESULTS, 2026-12-26). Newest cells + a cache of recently used old ones (64 rounds, ~40 MiB per card): ~0.2-0.4 ms per round at 256k (calculated). Prompts need a buffer of ~100 MiB per card at 256k, which is not in the VRAM budget above yet.
  - 2b. K/V in host RAM with a 4-way table of cells per layer: **done** at 100k (`patches/0142`, RESULTS "256k, step 2b"). Prompt batches copy the whole layer over the table, in place of a separate buffer.
  - **VRAM at 256k, MiB per card (calculated from the 12094 peak at 100k):** fixed part 11288, indexer 166, draft K/V 154, scores and mask for 256 queries at a time 96, buffer for one layer 136. Up to the limit of 12150 that leaves **~310 for the slots = ~58k cells** in each of the 10 layers. It fits, with no reserve.
  - 2c. **256k** (`-c 261888`): slice scores and mask, RAM limits from the table. Gates: needles at several depths, questions that need several passages (quality past 98k is untested), images, rollbacks past the hot tail, repeated prompts, RAM and VRAM peaks.
  - 2d. **400k** (`-c 409600`): **done**, 0143 + 0144 (RESULTS, 2026-12-27).

## Prompts: Strassen-Winograd (A35)
- Shapes: 6144 x 1024 x 2048 (3.3-4.0 TFLOPS), 2048 x 1024 x 2048 (2.7-3.4), 4096 x 1024 x 2048 (3.3-3.9). One level saves 1/8 of the products (`0.95 ms` ideal on 6144x1024x2048) and adds 15 additions of quarter matrices (`~294 MiB` FP32 traffic -> `~1.1-1.5 ms` at 200 GB/s, `est.`, so plain out-of-place Strassen likely loses; even fusing A-additions into `q8->F32` unpack leaves `~15-25 ms/1024` ceiling).
- First: 30-min bench with random data, time and error against plain SGEMM. **Stop below 5 % on the largest shape.** Then VRAM: the temporaries must fit into the scratch that is there.

## Change the quality (owner's word first)
| idea | first check | risk, expected gain |
|---|---|---|
| **Mixed KV `K=q8_0, V=q4_0` (`q5_0` backup)** (A9) | **done & deployed (`0150`, 2026-12-29, owner OK):** `BIG=2 NMAX=2 CTV=q4_0 fulltest.sh` **17/17 PASS** (`pp4096 476.39`, 380k `381 t/s` -> `65.7 t/s`, edits `107.26`, `11978 MiB`, `76 C`); Colab QA **95/96** (keep KV Hadamard rotation ON); 380k 3-depth needles **3/3**; `draftlog` 40-prompt **`85.79` vs `85.56 t/s`** | **Measured & deployed:** `416` vs `544 B/cell` (`-23.5 %` KV): **`+31.2 %` hot VRAM slots** (`56,952 -> 74,748`/layer), **`-1.0 GiB` pinned RAM** (`4250 -> 3250 MiB`), `-23.5 %` disk chat cache size |
| **Indexer `kpool` `F16 -> int8` (A44)** | **closed for speed (2026-12-29):** `bench_qsa_idx.cu` @ 380k `T=2` measured `INT8` `197.5 us` vs `F16` `184.6 us` (`-7 %` slower on Kepler due to `I2F`) | no speed win |
| **FWHT-256 + `Q4_0 (b64)` / `Q4_1 (b128)` for 24 `iq4_xs` gate/up layers** (A12) | **closed (Colab L4, 2026-12-29):** worse median & trimmed KLD than `IQ4_XS` under both frozen and free routing (`+0.09/+0.12` median, `+0.54/+0.71` trimmed x1e-3) | quality worse than `IQ4_XS` |
| **one cell list for both verify tokens** (Q9-1, report #10 — **deprioritized**) | KLD + ΔNLL on 98k-depth text + multi-turn needle; close immediately if above noise floor | **high quality risk**: token 1 loses 25-39 % of top-2050 cells (up to 50 % worst layer) and *SparseRepairer* shows inherited KV corruption; ceiling only -0.50..-0.63 ms at 95k (~0.1 ms short) |
| GDN state in FP16 with stochastic rounding | long-text KLD | quality drift; ~-0.25 ms per token (estimate) |
| LaRoSA / TEAL activation sparsity | KLD with plain top-k 10 / 20 / 30 % of the activations | probably fails like skipping weak experts did |

- Report for all of them: paired median and 99 % trimmed KLD, dNLL, and the noise floor of the text (KLD grows with the square of the error, dNLL has a linear part).

## Drafters, CI, upstream
| # | finding | check |
|---|---|---|
| **R7** | **DFlash2 with upstream fixes (`6d44fea7e`, `e24105dc9`) — CLOSED (Colab L4, 2026-12-29)** | Re-tested on our abliterated target across 24 prompts: **48.9 %** both-accepted (< 50 % break-even, trails `v3` 56.8 %: 2.18 vs 2.36 tok/round; Russian 48 % vs 72 %; width 3 unchanged). Closed. |
| **R7b** | **Colab A100 MTP pilot (`A1 K=1`, `A2 K=2 1/0.25`, `B EAGLE-3 h2+h20+h37`) — ALL CLOSED (2026-12-30)** | Trained on 245k on-policy corpus, tested on 120 + 24 math + 24 `head_test2` (`T=0` & `T=0.6`): `A1` `p1 = 81.4 %` = stock `81.3 %` (saturated, LK neutral), `A2` `2.365 tok/r`, `B` `2.351 tok/r`, Unsloth head `2.343 tok/r` — all trail already-deployed **`headA1` (`2.397 tok/r`, `p12 = 59.6 %`)**. Closed. |
| **R9** | no CI. Without a GPU these can run: `git am` of the series, compile, `tools/spillgate.py`, and "documented default = code default" (would have caught R1; 104 env switches in the code, 20 in the README) | Jenkins job on push (owner's word: change of the homelab). `tools/spill-baseline.txt` is from 2026-12-23, renew it first |

Upstream since our base (1c67757a4 -> 54fa06524, 2026-12-25): 397 commits in 11 days. `git am -3` stops at patch 0001; a trial merge of the finished tree conflicts in 21 files, 36 places, most in `gated_delta_net.cu` (6), `fusion.cu` and `ggml-cuda.cu` (4 each).

| # | commit | use | open question |
|---|---|---|---|
| U1 | 20dfac565 `--kv-offload-dir` (#34174) | K/V of the sparse attention layers in a mapped file, the CPU gathers the selected rows. Reference for Phase 2, or a quick quality test of 256k / 400k | does it work with `-sm tensor` and our cell lists; speed (likely slower than reads from pinned RAM) |
| U3 | b046a8d2d Hadamard-folded weights for Qwen4-Exp (#34647) | loader side of A12 (FWHT + Q4_1) | the kernel side is ours |
| U4 | 6d44fea7e, e24105dc9, 1d113fe07 | DFlash2, see R7 | acceptance first |

## Hardware settings (owner only, very last)
- **Core clock by VBIOS:** 875 -> 950 -> 1000 -> 1025-1050 MHz within the stock 925-950 mV, power limit <= 240-245 W, GDDR5 stays at 3004 MHz. **1025 MHz is published only with +25 mV and 275 W, by offsets on Windows; at the stock voltage it is untested** (`XBAR`/`L2C` scale ~0.90x with core clock; no way above 875 MHz under Linux on driver 470 was found, not tested here). Both cards: `est. -2.5..-3.0 ms/round` (`~87-89 t/s`, +13-15 %) and `-260..-310 ms/1024` prompts. **Safe fallback if `k40c_orig.rom` (rare cc 3.7 / GK210) does not parse cleanly in KBT v1.27:** leave K40c untouched and flash **K40m only** (upper limit, est.: ` -1.2..-1.7 ms/round` -> `~82-84 t/s` and `-150..-200 ms/1024` prompts, since K40m sets the pace on both phases). Exchanges and reads over PCIe do not scale with core clock. Checklist in PLAN.md.
- **PCIe, tested on 2026-12-29:** both cards stock MaxReadReq 512, relaxed ordering and ExtTag already on, ASPM off, MaxPayload 256 (K40m) and 128 (K40c, limit of its root port). `MaxReadReq=4096` via `setpci` measured **0.00 t/s delta** (`77.78` vs `77.78/77.73 t/s`, `25.2 ms/r`, RESULTS) -> **closed**.

## Facts to keep
- Skipping the `cont` of the attention gate on the CUDA side is unsafe: gallocr reuses `Qcur_full` after it. Do it in the graph (sigmoid on the strided view; the unary + mul fusion has a 3-D strided path).
- Another memory layout can change texts:
  `hc_up + HC_PRE` fuse depending on where the output lies in memory (RESULTS, 0082). Test layout changes with `KG_HC_FUSE=0`.
  `bench/qsa-glue.diff` was not run again with it; it was neutral in speed anyway.
