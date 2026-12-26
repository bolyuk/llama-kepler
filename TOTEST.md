# To test (state 0136, 2026-12-26)

How to check each open idea. The order of work is in PLAN.md; a confirmed item moves there or to DONE.md, numbers go to RESULTS.md. Checked and closed claims: `research/closed-claims.md`.
Numbers are `measured` (RESULTS) or `est.` (calculated, not run). Each new path sits behind an env switch.

## Two drafts per round (A34)
- Price today: 22.0 ms for 2 tokens, 26.4 for 3 (target alone); ~22.7 against ~29.1 ms per round. With `p1` = first draft accepted and `p12` = both accepted: (1 + p1 + p12) / 29.1 has to beat (1 + p1) / 22.7, so `p12` > ~0.50 at `p1` = 0.76.
- Heads on the rig: stock, v3 (`mtp-Qwen4-35B-A3B-chaintuned-v3`), A1 of the pilot. Same prompts for all: code, code with thinking, English, Russian, JSON.
- Runs: 1 draft with the stock head (reference); always 2; 2 with `KG_MTP_P_NEXT` 0.75 and 0.85. Greedy texts must equal the reference up to argmax ties.
- **Stop** if no setting wins on code without losing more than 1 % on prose. Put the stock head back afterwards (`bench/mtp-tail.py restore`).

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
  - **Design after 2a (not built):** per layer one table of W slots in VRAM, slot = cell mod W, with the cell number as tag. New cells are written to RAM and to their slot; a decode query that finds another tag reads the cell from pinned RAM and
    puts it into the slot. So the newest cells and the repeated old ones share one structure, without a separate LRU. Open: conflicts between a new and an old cell on the same slot; simulate W on the logged lists first.
    Prompt batches: copy the missing cells of one layer into a buffer, run the kernel of today on it.
  - **VRAM at 256k, MiB per card (calculated from the 12094 peak at 100k):** fixed part 11288, indexer 166, draft K/V 154, scores and mask for 256 queries at a time 96, buffer for one layer 136. Up to the limit of 12150 that leaves **~310 for the slots = ~58k cells** in each of the 10 layers. It fits, with no reserve.
  - 2b. K/V in RAM at today's `-c 102400`: output byte-identical, **stop if a round grows by more than 5 ms at 98k**.
  - 2c. **256k** (`-c 261888`): slice scores and mask, RAM limits from the table. Gates: needles at several depths, questions that need several passages (quality past 98k is untested), images, rollbacks past the hot tail, repeated prompts, RAM and VRAM peaks.
  - 2d. **400k** (`-c 409600`) only after 2c: lift the top-k limit, then the same gates.

## Prompts: Strassen-Winograd (A35)
- Shapes: 6144 x 1024 x 2048 (3.3-4.0 TFLOPS), 2048 x 1024 x 2048 (2.7-3.4), 4096 x 1024 x 2048 (3.3-3.9). One level saves 1/8 of the products and adds 15 additions of quarter matrices.
- First: a bench with random data, time and error against plain SGEMM. **Stop below 5 % on the largest shape.** Then VRAM: the temporaries must fit into the scratch that is there.

## Change the quality (owner's word first)
| idea | first check | risk, expected gain |
|---|---|---|
| **Mixed KV `K=q8_0, V=q5_0` (or `V=q4_0+FWHT`)** (report #4; basalt Qwen4 `k8v5` ΔKLD `+0.00024` vs int8) | paired KLD + ΔNLL + 98k needle for `-ctk q8_0 -ctv q5_0` (needs owner word on quality) | low (`V` is ~26x less sensitive than `K` on Qwen4); frees ~160-180 MiB/card (**~121-125k context in VRAM**) + **-0.10..-0.20 ms/round** at 95k |
| **Symmetric 16-level `sign + 3-bit LUT` codebook for 24 `iq4_xs` gate/up layers** (report #7; 1 `PRMT` lookup + sign bit, no `select`, no `x` rotation) or **FWHT-256 + Q4_1** | Colab: requantize one group (`gate/up 16-23`) from BF16 into `{+-m0..+-m7}` and `FWHT-256 + Q4_1`, measure paired median/99%-trimmed KLD + ΔNLL (frozen + free routing) before any CUDA kernel | quality risk (check ΔNLL per 2026-12-24 §6.3); **-0.35..-0.60 ms/round** at **0 MB** extra VRAM |
| **one cell list for both verify tokens** (Q9-1, report #10 — **deprioritized**) | KLD + ΔNLL on 98k-depth text + multi-turn needle; close immediately if above noise floor | **high quality risk**: token 1 loses 25-39 % of top-2050 cells (up to 50 % worst layer) and *SparseRepairer* shows inherited KV corruption; ceiling only -0.50..-0.63 ms at 95k (~0.1 ms short) |
| GDN state in FP16 with stochastic rounding | long-text KLD | quality drift; ~-0.25 ms per token (estimate) |
| LaRoSA / TEAL activation sparsity | KLD with plain top-k 10 / 20 / 30 % of the activations | probably fails like skipping weak experts did |

- Report for all of them: paired median and 99 % trimmed KLD, dNLL, and the noise floor of the text (KLD grows with the square of the error, dNLL has a linear part).

## Drafters, CI, upstream
| # | finding | check |
|---|---|---|
| **R7** | **DFlash2 was rejected on a broken path**: tested on 2026-12-16, 45 % acceptance blamed on the abliterated target. Upstream then fixed the target features (6d44fea7e, #33695: the attention input instead of the layer input, the GGUF must be converted again) and the draft vocabulary (e24105dc9, #34791); 1d113fe07 (#35642) gathers the features on the device | acceptance only, no port, stock upstream off the rig (Colab): new GGUF, our target, the 24 prompts, 2 drafts. **Stop below ~50 % of rounds with both drafts accepted** (calculated on 2026-12-26: ~29 ms against 22.7 ms per round, the cost of the draft itself not counted). The old `ggml-backend-meta.cpp` assert under `-sm tensor` matters only after that |
| **R9** | no CI. Without a GPU these can run: `git am` of the series, compile, `tools/spillgate.py`, and "documented default = code default" (would have caught R1; 104 env switches in the code, 20 in the README) | Jenkins job on push (owner's word: change of the homelab). `tools/spill-baseline.txt` is from 2026-12-23, renew it first |

Upstream since our base (1c67757a4 -> 54fa06524, 2026-12-25): 397 commits in 11 days. `git am -3` stops at patch 0001; a trial merge of the finished tree conflicts in 21 files, 36 places, most in `gated_delta_net.cu` (6), `fusion.cu` and `ggml-cuda.cu` (4 each).

| # | commit | use | open question |
|---|---|---|---|
| U1 | 20dfac565 `--kv-offload-dir` (#34174) | K/V of the sparse attention layers in a mapped file, the CPU gathers the selected rows. Reference for Phase 2, or a quick quality test of 256k / 400k | does it work with `-sm tensor` and our cell lists; speed (likely slower than reads from pinned RAM) |
| U3 | b046a8d2d Hadamard-folded weights for Qwen4-Exp (#34647) | loader side of A12 (FWHT + Q4_1) | the kernel side is ours |
| U4 | 6d44fea7e, e24105dc9, 1d113fe07 | DFlash2, see R7 | acceptance first |

## Hardware settings (owner only, very last)
- **Core clock by VBIOS:** 875 -> 950 -> 1000 -> 1025-1050 MHz within the stock 925-950 mV, power limit <= 240-245 W, GDDR5 stays at 3004 MHz. est. +10-18 %: 77.3 -> ~85-91 t/s. Exchanges and reads over PCIe do not scale with it. Checklist in PLAN.md.
- **PCIe, read on 2026-12-24:** both cards MaxReadReq 512, relaxed ordering and ExtTag already on, ASPM off, MaxPayload 256 (K40m) and 128 (K40c, limit of its root port). Left: MaxReadReq 4096 and StreamMemOps, est. at most -0.05..-0.15 ms per round.

## Facts to keep
- Skipping the `cont` of the attention gate on the CUDA side is unsafe: gallocr reuses `Qcur_full` after it. Do it in the graph (sigmoid on the strided view; the unary + mul fusion has a 3-D strided path).
- Another memory layout can change texts:
  `hc_up + HC_PRE` fuse depending on where the output lies in memory (RESULTS, 0082). Test layout changes with `KG_HC_FUSE=0`.
  `bench/qsa-glue.diff` was not run again with it; it was neutral in speed anyway.
