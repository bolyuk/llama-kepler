# Pending / to test (checked against RESULTS on 2026-12-25, state 0128)

Ideas that are not verified on the rig. A confirmed item moves to PLAN.md or DONE.md, numbers go to RESULTS.md. The order of work is in PLAN.md, "What is open";
this file says what the check is. New claims come in with the report for `research/2026-12-24-prompt.md`.

## Open
**Target order (owner, 2026-12-25, revised the same day at state 0128; VBIOS strictly last).** Numbers are `measured` (RESULTS) or `est.` (calculated, not run). Each new path sits behind an env switch.

**Phase 0: fixes, deployment and lossless speed**
0. **Before the deployment:** the sketch default (R1 below), then the joint KLD again (R4). R2 and R3 are small fixes and can follow in the next patch.
1. **Deploy 0127** (owner's word needed, not given yet), with `KG_TSK_T=64` in the unit if the default is not changed by then. Production is still 0109, which can abort on a repeated prompt (fixed in 0111) and starts at every boot. 0127 passed the full test (ab216, measured): 78.1 t/s,
   98k prompt 232 s, 12088 of 12206 MiB with `--spec-draft-n-ubatch 256`. 0128 (32k 445 -> 455, 50k 436 -> 448 t/s, ab217, measured) follows once it has passed the full test.
2. **0129 Megatron SP on the mirrored HC in the prefill** (in flight): est. -165..-175 ms per 1024 tokens (+7.5-8 %).
3. **Prefill `AllReduce(routed)` / `shexp` overlap**: est. -50..-100 ms per 1024 tokens (+2.2-4.4 %).
4. Low priority: `KG_KV_STEP=4096` for `n_kv >= 4096`, est. at most ~0.35 % per width (~60 ms per rebuild, once per 1024 tokens). 2048 brought nothing over 1024 (0113, measured).

5. **Profile a 3-token round again** (R6) and the fixed part of a chat turn (R8). Both only measure, and R6 decides what Phase 3 trains.

**Phase 1: global suffix tree, only after a simulation**
- Replay logged requests in `bench/samsim.py` with a tree built from earlier outputs. The 105-115 t/s of 0117 (measured) are edits and copies of text in the prompt; the hit rate on fresh prompts is unknown. Build it only if the simulation shows a gain.

**Phase 2: context of 256k, then 400k (q8_0 K/V in VRAM + pinned RAM, owner approved)**
- **Host RAM, 16 GB in total (est.):**

| item | size | note |
|---|---|---|
| pinned K/V, write-through | <= 4.6 GiB at 400k, <= 2.9 GiB at 256k | 544 bytes per cell, layer and card; 10 target layers + 1 of the draft head |
| `--cache-ram` | 0, or at most 1024 MiB | default 8192. **Cost:** with one slot, a switch to another chat reads its whole prompt again. `--slot-save-path` does not replace it: save and restore are explicit `POST /slots/0` calls. Upstream has a disk cache (U2), but it only takes what the RAM cache drops, so it needs `--cache-ram` > 0 |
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
- **Speed at 400k (est.):** 24.7 ms per round at 98k (measured) + ~1.7 indexer + ~1.0-1.4 top-k + ~1.0-3.8 K/V reads from RAM (`bench/pinkv.cu`, not measured next to the AllReduces) = 28.4-31.6 ms, **~55-61 t/s**. A full 400k prompt: ~16-20 min.
- **Steps, each with a stop criterion:**
  - 2.0. Task benchmark (R5) at 32k and 98k first: it says whether the model still answers well at a length before kernels are written for it. Upstream `--kv-offload-dir` (U1) may give the same answer for 256k / 400k without own kernels.
  - 2a. Log the age of the selected cells on a long chat and on code (PLAN A15); it sets the size of the hot tier.
  - 2b. K/V in RAM at today's `-c 102400`: output byte-identical, **stop if a round grows by more than 5 ms at 98k**.
  - 2c. **256k** (`-c 261888`): slice scores and mask, RAM limits from the table. Gates: needles at several depths, questions that need several passages (quality past 98k is untested), images, rollbacks past the hot tail, repeated prompts, RAM and VRAM peaks.
  - 2d. **400k** (`-c 409600`) only after 2c: lift the top-k limit, then the same gates.

**Phase 3: MTP head distilled at `K_train = 1`** (after R6: if a 3-token round gets below ~28 ms, the second token is worth training too; Colab, 0 VRAM; does not need the rig, so it can run in parallel; owner's word needed). First-token acceptance 0.75 -> 0.78-0.82, est. -0.40..-0.90 ms per round. Offline ablation of the inputs `[L2, L20, L37]` on the same data.

**Phase 4: changes the results, gated by KLD + dNLL + needle**
- **BLASST V-cell skip (1e-6) + `exp2f`** in 0122 / 0123: est. -70..-100 ms per 1024 tokens (+3.1-4.4 %) and -0.15..-0.28 ms per round at 98k. Not lossless, but the expected change is below the noise floor, so it may run earlier than the rest of this phase.
- Owner's word on quality, after the numbers: `V = q5_0` (est. 160-180 MiB per card, hot tier ~73k -> ~95k); `sign + 3-bit` or `FWHT + Q4_1` for the `iq4_xs` gate/up (one group on Colab first, est. -0.35..-0.60 ms per round).

**Phase 5: hardware, very last, owner only**
- `MaxReadReq 4096` and `StreamMemOps` first (no flash, est. at most -0.05..-0.15 ms per round).
- VBIOS, core only, 1000-1050 MHz, GDDR5 stays at 3004 MHz: on its own est. +10-18 % from 78.1 t/s = **~86-92 t/s**. AllReduces and K/V reads over PCIe do not scale with the core clock.

| idea | first check | risk, expected gain |
|---|---|---|
| **MTP `blk.40` self-distillation strictly at `K_train = 1`** (2026-12-24 report #2; *SPEED* COLM'26 explains `v3`/`A1` flat `alpha1` via multi-step capacity trade-off) | Colab: 100K clean tokens from our abliterated Mix-33G (EN + RU + code + thinking, repeat-filtered), Top-10k KL + LK / Reverse-KL strictly on step `k = 1`, graft via `bench/mtp-tail.py`, `bench/head_test2.py` | low (0 C++ changes, 0 VRAM); estimate **-0.40..-0.90 ms/round** (`alpha1` 0.75 -> 0.78-0.82 -> ~76-78 t/s). Also run offline ablation of 3-layer input `[L2, L20, L37]` (EAGLE-3) on the same 100K tokens before touching C++ |
| **Fix 0098 draft-length switch penalty (+0.9..2.0 ms) + Cascade block hysteresis + `H_target` 0-draft skip before head** (report #3 + MobiInfer `allowed_k_mask` / `U(k)`) | **checked, true** (ab160, RESULTS): 6028 captures against 2063 without the limit, 73.35 -> 74.30 t/s; **selective graph caching checked, no gain** (ab170, RESULTS: a 3-token pass in only 6 % of the rounds); it was: (cache only hot widths `NC=2, 3`, run rare widths `NC=1, 4+` eagerly so VRAM stays ~160 graphs instead of +330 MiB across 4-5 widths) + discrete `allowed_k_mask` with `U(k) = (1 + sum S_j)/(1 + alpha*k)` (clean-room idea from MobiInfer). `kepler_hc_site_q8r` for `NC = 3, 4` (A4): **done, 0112**; offline sim of `H_target` threshold (`p1 < 0.36` before draft head saves 6.3 ms) on logged 24 prompts | low; estimate **-0.25..-0.55 ms/round** (and unlocks `n-max 2` beating `n-max 1` once `NC=3` `hc_site` + selective graph cache land) |
| **Hybrid `3x PRMT + 1x I2F.S8/U8` pipe balancing** (load idle `32 ops/clk` CVT/SFU pipe alongside saturated `87 ops/clk` `PRMT` in `q8r`, `iq4_xs`, `q4_K/q5_K`) | 10 min test in `bench/opthr3.cu` (`3xPRMT + 1xI2F` vs `4xPRMT`, check `cuobjdump -sass` emits `I2F.F32.S8 R, R.Bx` without `BFE`), then `bench/px.cu` | none for quality (100 % bit-exact, 0 VRAM); estimate **-0.4..-0.9 ms/round** across `13.3 ms` of `q8r` + expert kernels |
| **Megatron Sequence Parallelism on mirrored 4-stream HC in prefill** (2026-12-25 audit; `hc_post 24 + RMSNorm 28 + hc_down 142 + hc_up 130 + HC_PRE 25 = 349 ms` / 1024 tok duplicated on both cards!) | Pilot first (bit-exact, no `res_hc` sharding): token-split `hc_down` (`260x8192`, 512/512 tok) + FP32 AllGather of `[260, 512]` (532 KB/card ≈ 8 ms total -> est. **-60 ms / +2.7 %**). Full SP: replace `AllReduce` (`4.2 MB` D2H+H2D) with `Reduce-Scatter` (2.1 MB) -> local 512-tok HC site (with local `inject`) -> `AllGather` `cur` (2.1 MB) = **0 extra PCIe bytes** | none for quality (exact FP32 or same int16 wire as `0092`, 0 extra VRAM); est. **-165..-175 ms / 1024 tok (+7.5-8.0 % prefill)** |
| **BLASST / Skip-Softmax warp-uniform V-cell skip + `exp2f` in `kepler-qsa.cu` (`0122`, `0123`)** (separated from lossy `V=q5_0` below) | Pre-scale `Q` by `scale * M_LOG2E` (`__exp2f` instead of 336M IEEE `expf` calls); in `0122`/`0123` all 32 lanes of a warp share the same 4 heads, so `max(p) < 1e-6f` is 100 % warp-uniform (0 divergence). Build `uint32_t live_mask` at softmax and iterate `__ffs(mask)` with prefetch of next live cell; in `0122` (no split-K) also add tile skip `m_tile - mx < -13.8f`. Measure KLD + needle | changes the results slightly, so it is gated (Phase 4); expected `KLD < 1e-4`, below the noise floor, 0 VRAM; est. **-70..-100 ms / 1024 tok (+3.1-4.4 % prefill)** + **-0.15..-0.28 ms/round at 98k decode** |
| **Prefill `AllReduce(routed)` / `shexp` compute-comm overlap on dual DMA engines** (`0092` AR is ~190 ms / 8.6 % of prefill on `main_stream`) | Microbench + prototype in MoE layers (40 of 80 ARs): start `routed` `int16` D2H+H2D on a copy stream immediately after `kepler_mmid_gemm` while `main_stream` runs `shexp_gate_up + shexp_down` (~1.5 ms/layer = ~60 ms hidden), or 2-chunk pipeline with SP above | none for quality (0 extra VRAM); est. **-50..-100 ms / 1024 tok (+2.2-4.4 % prefill)** |
| **Mixed KV `K=q8_0, V=q5_0` (or `V=q4_0+FWHT`)** (report #4; basalt Qwen4 `k8v5` ΔKLD `+0.00024` vs int8) | paired KLD + ΔNLL + 98k needle for `-ctk q8_0 -ctv q5_0` (needs owner word on quality) | low (`V` is ~26x less sensitive than `K` on Qwen4); frees ~160-180 MiB/card (**~121-125k context in VRAM**) + **-0.10..-0.20 ms/round** at 95k |
| **Symmetric 16-level `sign + 3-bit LUT` codebook for 24 `iq4_xs` gate/up layers** (report #7; 1 `PRMT` lookup + sign bit, no `select`, no `x` rotation) or **FWHT-256 + Q4_1** | Colab: requantize one group (`gate/up 16-23`) from BF16 into `{+-m0..+-m7}` and `FWHT-256 + Q4_1`, measure paired median/99%-trimmed KLD + ΔNLL (frozen + free routing) before any CUDA kernel | quality risk (check ΔNLL per 2026-12-24 §6.3); **-0.35..-0.60 ms/round** at **0 MB** extra VRAM |
| **one cell list for both verify tokens** (Q9-1, report #10 — **deprioritized**) | KLD + ΔNLL on 98k-depth text + multi-turn needle; close immediately if above noise floor | **high quality risk**: token 1 loses 25-39 % of top-2050 cells (up to 50 % worst layer) and *SparseRepairer* shows inherited KV corruption; ceiling only -0.50..-0.63 ms at 95k (~0.1 ms short) |
| **Global Suffix Tree (`SuffixDecoding`, NeurIPS Spotlight) on top of `0068`/`0117` SAM** (Phase 1; 0 VRAM, ~50-100 MB CPU RAM) | Keep a persistent global suffix tree over past generated outputs / code templates alongside the per-request SAM, gated by node frequency (`count / parent_count`) + `0117` miss backoff; **simulate first** (Phase 1) | none for quality (0 VRAM); gain unknown until simulated, 105-115 t/s is measured only on edits and copies of prompt text |
| **256k, then 400k: q8_0 K/V in VRAM + pinned RAM** (**owner approved 2026-12-25**) | Phase 2 above: budgets, steps 2a-2d and stop criteria | none for the K/V format (q8_0 as today), quality past 98k untested; est. ~55-61 t/s at 400k on stock clocks |
| GDN state in FP16 with stochastic rounding | long-text KLD | quality drift; ~-0.25 ms per token (estimate) |
| LaRoSA / TEAL activation sparsity | KLD with plain top-k 10 / 20 / 30 % of the activations | probably fails like skipping weak experts did |

## From the repo review of 2026-12-25 (another session, reading only: no build, no run, state 0128)
"read" = seen in the code, "calculated" = from numbers in RESULTS. Nothing here is measured. PLAN rows A23-A33.

| # | finding | check / fix |
|---|---|---|
| **R1** | **0072 runs with 16 candidates per block, not 64** (read). `kepler-gemv.cu:4163` falls back to `16` without `KG_TSK_T`; the commit message and RESULTS ("interleaved, 64, unbiased (default)") say 64. In this repo only the KLD scripts (`kld72*_run.sh`, `tv_run.sh`) set it; the unit on the rig was not looked at. RESULTS, old row scale: 16 = KLD 0.041, top-1 99.84 %; 64 = 0.016, 99.98 % (0.018, 100 % with the unbiased scale). It would fit the 0.0468 and +5.5 % perplexity of ab145, but the texts differ and 16 with the unbiased scale was never measured | `systemctl show llama-server -p Environment`, then KLD + TV top-k 40 with `KG_TSK_T` unset / 16 / 64 on the ab145 text. Unset = 16 confirms it: default to 64. Cost by the 0072 table ~0.3 % (tg128 51.95 vs 52.08) |
| **R2** | requests that sample the full vocabulary (`top_k <= 0`) or ask for logprobs get the sketched tail without a notice (read): `KG_TARGET_SKETCH` is one static env for the process, `common/sampling.cpp` turns off only the prefilter for them | exact lm_head for such a request, or a line in the README. Compare logprobs with a `KG_TARGET_SKETCH=0` run |
| **R3** | **possible hang in 0128** (read, not reproduced; same class as 0112 / 0114): with `rows_skipped`, `process()` goes straight to `flush_deferred()` and the target is not synchronized. If the last ubatch of the target has <= 8 tokens (kernels that wait for the whole grid) and deferred draft rows follow, kernels of two contexts can wait for each other. The per-device scratch buffers are shared by both contexts too | reproduce: long prompt, a text chunk of ~1028 tokens before an image in the middle, deferred rows left from the turn before. Fix: `llama_synchronize(ctx_tgt)` before the flush when `batch size % n_ubatch` is 1..8 |
| **R4** | the joint KLD of the whole production set was last run at 0104 (ab145); 0105-0128 have only pairwise checks | ab145 again on code + English + Russian, sketch on and off, after R1. Part of every full test from then on |
| **R5** | quality is known only as KLD / perplexity and one needle at 98k (one depth, one code word); no task benchmark was ever run | small fixed set: code, reasoning, Russian, tool calls, questions that need several passages at 32k and 98k; paired against BF16 or Q8 (reference on Colab), temp 0. Report the paired difference, not the score alone |
| **R6** | the price of the 3rd token was last taken apart on 2026-12-22 (+6.8 ms), before 0105-0115. Now a 3-token round is 29.4-30.4 ms against 22.5-23.0, so ~7 ms; the 2nd token costs ~4 | kprof3 of a 2- and a 3-token round on the same build. Calculated: at 0.75 / 0.58 acceptance a 3-token round breaks even at ~28 ms; 27 ms = ~80 t/s, 25.5 ms = ~85. First candidate: the router phase of 0115, which is for 2 tokens only |
| **R7** | **DFlash2 was rejected on a broken path**: tested on 2026-12-16, 45 % acceptance blamed on the abliterated target. Upstream then fixed the target features (6d44fea7e, #33695: the attention input instead of the layer input, the GGUF must be converted again) and the draft vocabulary (e24105dc9, #34791); 1d113fe07 (#35642) gathers the features on the device | acceptance only, no port, stock upstream off the rig (Colab): new GGUF, our target, the 24 prompts, 2 drafts. **Stop below ~67 % accepted / drafted** (calculated: 2.33 tokens per 30 ms round to equal MTP, the draft itself not counted). The old `ggml-backend-meta.cpp` assert under `-sm tensor` matters only after that |
| **R8** | short turns have a large fixed part: 22 / 85 / 125 new tokens take 0.61 / 1.02 / 1.13 s of prompt time (RESULTS, 0116); prompts of 32-128 tokens run at only 151-250 t/s. For a voice assistant this counts more than +5 % decode | timeline of one turn: checkpoint restore (70 MiB), graph builds and captures, ubatches of 5-255 tokens on slow paths, trailing 4 tokens. Then decide |
| **R9** | no CI. Without a GPU these can run: `git am` of the series, compile, `tools/spillgate.py`, and "documented default = code default" (would have caught R1; 104 env switches in the code, 20 in the README) | Jenkins job on push (owner's word: change of the homelab). `tools/spill-baseline.txt` is from 2026-12-23, renew it first |
| **R10** | the full production test is a chain of `ab*.sh` with paths under `/opt/llm/tmp`; it prints numbers without limits, and parts exist only on the rig | one script in `bench/` with pass / fail limits: t/s, KLD, needles, repeated prompts, VRAM peak, temperature |
| **R11** | small: the README quick start binds `0.0.0.0` without `--api-key` and lacks `-np 1` and `-ctkd/-ctvd q8_0`; `build.sh` does `checkout -B kepler` and so overwrites a local branch of that name | fix the text; let `build.sh` stop when the branch has commits of its own |

## Upstream since our base (1c67757a4 -> 54fa06524, 2026-12-25: 397 commits in 11 days)
**Rebase test:** `git am -3` stops at patch 0001 (`mm.cu`). A trial merge of the finished tree conflicts in 21 files, 36 places, most in `gated_delta_net.cu` (6), `fusion.cu` and `ggml-cuda.cu` (4 each); conflicts in meaning do not show there.
So: take single commits now, move the whole base once, before Phase 2c at the latest, since both touch the K/V cache code.

| # | commit | use | open question |
|---|---|---|---|
| U1 | 20dfac565 `--kv-offload-dir` (#34174) | K/V of the sparse attention layers in a mapped file, the CPU gathers the selected rows. Reference for Phase 2, or a quick quality test of 256k / 400k | does it work with `-sm tensor` and our cell lists; speed (likely slower than reads from pinned RAM) |
| U2 | 571cefad8 `--cache-disk` (#32303) | prompts dropped from the RAM cache go to disk and come back, also after a restart: chat switches without a full prompt | needs `--cache-ram` > 0; size of one 100k state; restore with our compact indexer cache (0082) and the draft context |
| U3 | b046a8d2d Hadamard-folded weights for Qwen4-Exp (#34647) | loader side of A12 (FWHT + Q4_1) | the kernel side is ours |
| U4 | 6d44fea7e, e24105dc9, 1d113fe07 | DFlash2, see R7 | acceptance first |
| U5 | 4e3b93a46 one-column `MUL_MAT_ID` store past the expert rows (#32159); 9fe57f753 out-of-range `id_slot` in the server (#34510) | bug fixes, small | the first matters only where the stock kernel still runs |
| - | d316259b1 shared compute buffers of target and draft (#34202) | none here: c000059b9 turns it off for `-sm tensor` | - |

## Open, but a change of the system: owner's word needed
- **VBIOS clocks / voltage — VERY LAST STEP (Phase 5, only after Phases 0-4 are complete; highest single lever: on its own est. +10-18 %, 78.1 -> ~86-92 t/s decode):** raise **core only** (`GPC/SYS/XBAR/L2C`: `875 -> 950 -> 1000 -> 1025-1050 MHz`) within stock `925-950 mV`, `PL <= 240-245 W` (700 W PSU), and **keep GDDR5 at stock `3004 MHz`** (no VRAM temp sensor, K40m has 2 retired pages). Dump both ROMs first; verify `k40c_orig.rom` (`GK210`, `cc 3.7`) parses cleanly in KBT v1.27 before touching K40c; flash K40m first -> `vramtest.cu` + MD5 + `pp4096` watts. Never `--eraseeeprom` or `-6`.
- **PCIe settings, read on 2026-12-24** (`lspci -vv`, nothing changed): both cards MaxReadReq 512, relaxed ordering **already on**, ExtTag on, ASPM off; MaxPayload 256 on the K40m, 128 on the
  K40c because its root port 00:01.1 supports no more. So `pcie_bus_perf` and `pcie_aspm=off` change nothing; left are MaxReadReq 4096 and StreamMemOps. est. at most -0.05..-0.15 ms per round.
- Q4_K down experts in layers 32-39, or Q4_K gate/up in 0-23 (PLAN "What is open", `research/2026-12-24-sensitivity-map.md`).

## Closed by 2026-12-24 deep research (post-0109) — do not reopen
| idea | why closed |
|---|---|
| Lossless `iq4_xs` nibble recode removing `select` `PRMT` | Proven impossible by exhaustive search: `kvalues_iq4nl` has no constant pair diff/sum/XOR; exact-rounding polynomial needs deg 4 (costlier than 2x`PRMT`+`select`). Use lossy requant from BF16 (`sign + 3-bit LUT` above) instead. |
| GK110 SIMD video insns (`vadd4`, `vmin4`, `vabsdiff4`) | 32 ops/clk/SMX (3x slower than `LOP`/`PRMT`, 5x slower than `FFMA`), no `dp4a`/`vmad4`. |
| Packing 2 narrow products into one `FFMA` or `DFMA` (1/3 rate) | Mathematically inseparable with FP32 `x`; quantized `x_int` leaves only 3 bits in FP32 and `DFMA` (64/clk -> 128 muls/clk) is slower than plain `FFMA` (153-168/clk) at 2x accumulator regs. |
| Full-layer persistent megakernel on Kepler (no cooperative launch) | `K40m` (64K regs/SMX, 15 SMX): scheduler blocks cost >= 6.7 % SMX each, max-phase reg budget kills occupancy and blows cold I-cache (`0081`). Limit fusion to small reg-matched islands (e.g. `hc_site + router` <= 64 regs, <= 0.25 ms). |
| Hand-written SASS SGEMM for prefill | `cuBLAS 11.8` already hits 3.34-3.75 TFLOPS (66-74 % peak) after `0099`/`0100`; CUDA C++ cannot beat it, and dual-ISA (`sm_35`+`sm_37`) SASS would save only ~5-6 % prefill / 0 ms decode for huge effort. |
| Zero-shot Sync-Point Drop (skipping ARs) / DTP / Ladder Residual | Skipping AR before Qwen4's HC + MoE router desyncs top-8 expert selection across cards; DTP/Ladder require retraining. |
| Eval note (§6.1-6.3, *Displacement Is Not Direction* + `arXiv:2610.20826`) | Keep in mind for all future quant gates: KLD is `O(\|dz\|^2)` while `ΔNLL` has a first-order `O(\|dz\|)` directional term (explains `gate/up 32-39` KLD +0.0006 vs ΔNLL +0.0044); always log paired median + 99%-trimmed KLD + ΔNLL alongside a flipped-bit noise control. |

## v6 claims (`research/2026-12-23-report-post-0091.md`, written against 0091)
Checked against our code and RESULTS on 2026-12-23. "Measure" = the named check comes before any kernel work.

| claim | our check | status |
|---|---|---|
| Q6-A smaller AllReduce wire for the prefill, -246 ms per 1024 tokens | right direction; the ceiling of half size is ~190 ms (RESULTS) | **done**: 0092, int16 +5.4 %; its claim that int8 per 32 values beats FP16 is refuted (KLD 0.0089 vs 0.0069) |
| Q9-2 MTP head only on the end of a long prompt | the head runs over the whole prompt in ubatches of 128; the draft never needs all of it | **works with the start kept**: first 1024 + last 4096 tokens, prompts -6.6 % time, same generation speed (RESULTS) |
| Q5-A union of the cell lists of neighbouring queries | its premise (75 % of the time is K/V decoding) does not fit our count: ~4.5-6 bytes of shared memory per FMA is the limit | **closed 2026-12-23**: 1.4 / 1.9 / 2.7, no gain (RESULTS) |
| Q4-A hot experts: decode once + SGEMM | the experts are skewed enough (59-67 % of the pairs in full tiles of 64), but cuBLAS is not faster than our kernel there | **closed**, RESULTS |
| Q9-4 hot experts in Q4_K (~47 MiB) | top 50 cover 76-82 % of the second half of the same text | at most ~1.5 % per round and two formats in one tensor: not planned |
| Q9-3 hc_post + norm in one prefill kernel, -40..-60 ms | measured: -0.14 ms per call where the buffers allow it, 398.0 vs 399.1 t/s in the model | **closed**, neutral (ab159) |
| Q9-1 one cell list for all verify tokens | changes the result, needs a KLD run | **open** |
| Q9-5 integer divisions in hot kernels | found in hc_post of prompt batches | **done**, 0101, +4.0 % |
| Q8a GDRCopy with two relay threads | a half-size wire cut the AllReduce alone 29.4 -> 17.8 us and gave +0.3 % end to end on decode; also needs a kernel module | low priority |
| Q7 | low return | not planned |
| Q1, Q3, Q8b, Q8c | the report found nothing, same as we did | closed |

## From the code review of 2026-12-23 (another session, reading only)
| finding | status |
|---|---|
| prefilter off with grammars | **done**, 0096 |
| suffix window 32768 | **done**, 0097 |
| suffix drafts off with probabilistic drafting | true; probabilistic is within noise of greedy (RESULTS), left alone |
| `kg_ar_dt_exchange` waits without a limit; the watchdog sends SIGTERM only | **done** in the watchdog, 2026-12-23: SIGKILL after 10 s, hang detection over `/slots`. Tested with a frozen server: restarted. The wait itself is unchanged |
| does 0067 still need the reset of the graph cache on prefill | left in (2026-12-24): it is a correctness fix (garbage and wrong acceptance without it) and costs one graph capture per prompt |
| `KG_HC_FUSE_DEPS` back in, so texts do not depend on the memory layout there | left out (2026-12-24): neutral in speed, no wrong results without it |
| int16 wire turns NaN into 0 | **fixed**, 0104 |
| window of the draft head after a step back of more than 4096 tokens: it only has the first 1024 and the new ones | true from reading, left alone: the head then sees the first 1024 and the new tokens. Even 2048 instead of 4096 costs only 0.4 t/s (RESULTS), the state of the missing tokens would need a new prefill |
| gates used one 16k chunk of code | true; use code + prose + Russian and an error over chunks. Floor: 0.0043 mean, 0.00044 median on our mix2k text (RESULTS, "Noise floor") |
| no joint KLD of decode kernels, sketch and the rest of the production settings | **done** 2026-12-23: kernels at the noise floor, q8_0 K/V is the only measurable part (RESULTS) |
| head after suffix drafts: 5+ tokens to catch up on, no cached graph, ~8 ms | split into fours: no gain (RESULTS), closed |

## Closed items of the older reports (v4 of 2026-12-21, v5 of 2026-12-21)
| item | result |
|---|---|
| q8r_exact (old 0071) | negative, dropped |
| n-gram embedding resident in RAM | +0-2.5 % on new text only, RAM is needed elsewhere |
| texture unit for q8 decode; BC4 experts | 8-10 % slower; format rejected by driver 470 |
| expert dedup in the verify pass | ~0.6 % at best with x in registers, not integrated |
| tuned MTP heads (v3, Dec-7, A1), 2 drafts | 1 draft with the stock head stays fastest over all prompt types; 2 drafts pay on code without thinking only. Next attempt: PLAN item 26 |
| gate on the top-1 probability (`KG_MTP_P_NEXT`) | in the tree, opt-in |
| dense_i8, 5/6-bit dense | quality |
| 0x4B000000 decode for iq4_xs; pre-unpacked q4_K scales | no I2F there since 0021; 0107 unpacks four scales at once instead, no extra memory |
| time budget by hand | replaced by real profiles (kprof3 works again; last one after 0107) |
| hyper-connection bridge kernel | done as 0105 + 0109, ~+1.7 % together (the report expected more) |
| fewer launches around the sparse attention | neutral (`bench/qsa-glue.diff`) |
| IQ4_XS -> Q4_K for 24 gate/up layers | measured: ~-2 % ms per round, needs 237 MiB per card, owner decides |
| K/V in q8_0, `-ub 1024`, prefix cache over turns | done (0083, 0091 settings, RESULTS) |
| Xeon, both cards on Gen3 x8 | done 2026-12-21 / 2026-12-23 |
| shape autotuner, sm_37 code, DFlash2 | closed for this model and these cards (RESULTS, PLAN 11 and 20); DFlash2: acceptance to be measured again, R7 |
| DFloat11 / NeuZip, W4A4 / q8_1 activations | rejected: our weights are not BF16; no dp4a on GK110 |

## Facts to keep
- Skipping the `cont` of the attention gate on the CUDA side is unsafe: gallocr reuses `Qcur_full` after it. Do it in the graph (sigmoid on the strided view; the unary + mul fusion has a 3-D strided path).
- Another memory layout can change texts:
  `hc_up + HC_PRE` fuse depending on where the output lies in memory (RESULTS, 0082). Test layout changes with `KG_HC_FUSE=0`.
  `bench/qsa-glue.diff` was not run again with it; it was neutral in speed anyway.
