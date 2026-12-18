# Plan: everything the two K40s can give for Qwen4-35B-A3B

Single-model project: anything that only helps this model is in scope (custom formats, hand-fused kernels, SASS).
Targets: 50 t/s first (owner, 2026-12-16; reached with MTP), then as far as the hardware goes. Numbers and negatives:
RESULTS.md. Work through the queue without asking between items (owner); push after each finished item.

## Status (2026-12-18, patches up to 0070)
- Config: `-sm tensor -ts 50/50 -fa 1`, MTP `--spec-type draft-mtp --spec-draft-n-max 1`, env `KG_MTP_SKETCH=1`,
  original MTP head (the unsloth Dec-7 head does not help n-max 1). K40m CPU x16, K40c CPU 00:06.0 x4, Celeron G1610.
- llama-bench tg128 **50.26** (0070 +1.23 % over 0069's 49.65 — first time > 50 t/s in `llama-bench`!), **47.42–47.82** (`d8192`), **45.11** (`d16384`); pp512 ~245-250; pp3/pp4 **33.71** / **39.89** ms (`pp3` **88.98**, `pp4` **100.27 t/s** — first time > 100 t/s!).
  `llama-server` **plain decode (no MTP)** warm r2+r3 mean: **53.71 t/s** (peak **53.85 t/s**, +1.43 % over 0069's 52.95).
  CLI MTP (0070): `p2` **64.22 t/s** (byte-identical MD5 `0dc2d21a...`, `93.2 %` accept); `p1` **60.69 t/s** (0069).
  `llama-server` **MTP `n-max 1` + SAM (`0068..0070`)**:
  - Fresh chat (`srvhash` 3x3 warm r2+r3): **61.7–62.1 t/s** mean (p2 `61.63 -> 61.94 t/s` [+0.50 %, identical `142/112`], p3 `63.1–63.4 t/s`).
  - Verbatim code edit (512 tok, byte-identical MD5, 0068): `68.03 ->` **`75.63 t/s` (+11.2 %)**, **`98.5 %` acceptance** (`327/332`), **peak 3s window `tg_3s = 85.15 t/s`!**
- Stock unsloth UD-IQ4_XS for comparison: tg 27.5 (its IQ4_XS gate/up miss our Kepler GEMV paths).

## Limits (per token, `-sm tensor -ts 50/50`)
- Weights read: 3.0 GB/token (`bench/ggbytes.py`): dense q8_0 1.86 GB, experts 0.57 (8 of 256), lm_head q6_K 0.42,
  f32 router 0.08, bf16 0.07. Per card ~1.7 GB (hc + router are mirrored).
- Read ceiling 260 GB/s per card (`bench/bw.cu`, ECC off) -> **~6.6 ms/token, ~150 t/s: physical bound**, unreachable.
- Kepler bound for 4-bit weights is the integer unpack, not DRAM: below ~6 bits time scales with the number of
  weights, not bytes. q8r runs at 190-215 GB/s, q4_K/iq4_xs MoE GEMV at 100-130 GB/s (~65 % of what the op mix allows).
- Realistic floor with the current structure: ~18 ms/token -> ~55 t/s plain, ~60-63 with MTP n-max 1.
  Past that only with the "approach change" stages below (~13-14 ms -> ~70 plain / ~80 MTP).

## Queue (open, in order)
1. [x] (2026-12-17, refuted: production loads ~15 % over a plain read, arithmetic +75-80 % - issue-bound; lever =
       format, stage 3; RESULTS) **GEMV load-latency hypothesis** (external review): measure production q45_K / iq4_xs GB/s on real Qwen4
       shapes vs a read-only kernel (old NOCOMP ~25 us vs V3 ~40 us), regs/spills and loads in flight per SM on K40m
       and K40c. Gap > ~15 % -> dependency graph LDG -> unpack -> FFMA and a hand-reordered SASS of one kernel (needs
       KeplerAs grammar for LDG.E.T/.128.T, IADD32I.CC, TEXDEPBAR or an ELF instruction reorderer); then Q4_K vs Q6_K
       load scheduling, register allocation, a GK110-specific GEMV layout. Small gap -> close with numbers.
2. [x] (0051: bit planes B=5, 208 vs 354 us, acceptance unchanged; cache freed in buffer_free) **MTP sketch scorer (0041 `kgs_score`)**: ~365 us vs ~122 us DRAM floor (31.8 MB per card). The 40 KB nibble
       LUT T[K/4][16] = 1 block/SM on the K40m + bank conflicts on 512 lookups per row. Quantise x into 4-5 bit planes
       (~1.25 KB smem, warp broadcast), score = sum_b 2^b * popc(w & xplane[b]) with precomputed popc(w): DRAM-bound
       ~130-160 us, ~-0.2 ms per draft on both cards (~+1 % MTP). Ranking changes -> acceptance A/B.
       Same patch: fix the `kgs_cache` leak (raw cudaMalloc ~32 MB/card, no forget hook in buffer_free_buffer, unlike q8r).
3. [x] (0051: (c) done; (a) negative twice, (b) kept the system fence - RESULTS) **0046 follow-ups** (code review, confirmed): (a) while warp 0 spins on the PCIe flags (~10-18 us) the other
       warps of `kg_ar_hc_post_rms_norm_f32` idle - compute post/expf and load residual (32 KB) + gamma (32 KB) in the
       wait; (b) drop the third `__threadfence_system()` after the spin (allreduce.cuh:90), `ld.cg` / `__threadfence()`
       before reading the peer data is enough; (c) correctness: `graph->ar_prefix` is a bool - check the pending AR's
       tensor / ctr at replay; `ggml_cuda_ar_pipeline_free` must clear `g_ar_pending[dev]`.
4. [x] (0060: **CLOSED / DONE** — literal LL-64 `{val, token}` 8B tested **negative** in `bench/arll.cu`: 19.4->22.8 us 1 tok,
       29.4->39.9 us 2 tok, 39.5->58.3 us 3 tok due to 2x wire bytes on K40c PCIe 2.0 x4; implemented **`ld.global.cv`
       acquire (drops 3rd `__threadfence_system()`) + 4 flags (`KG_AR_DT_FLAGS=4`)**: -1.5 us/AR standalone [19.4->18.0 /
       29.4->27.9 / 39.5->37.9 us], bit-identical F32, `llama-server` MTP warm mean 54.43 -> **54.94 t/s** [+0.94 %],
       plain server **46.37 t/s**; also added opt-in `KG_AR_FMT=1/2` [FP16/BF16 half-wire, symmetric `q(a)+q(b)` rounding]:
       standalone 12.8/17.8/22.8 us, FP16 KLD clean [same top-1 99.21 %, mean KLD 0.0091], BF16 worse [96.83 %], but
       end-to-end gain only +0.3-0.5 % because K40c arrives early and K40m x16 [6 GB/s] is on the critical path -> kept
       default `KG_AR_FMT=0`; all 9 `kg_ar_*` kernels `STACK:0 LOCAL:0`) **LL-style AllReduce**.
5. [~] (2026-12-18: tested `kepler_qsa_dec_v2` [`B=4` double-buffered 8 KB smem, `NSPLITS=60/30`, all 4 kernels `STACK:0`]
       in `fattn-tile.cuh` vs post-`0049` `flash_attn_tile` [`nbatch_K=64`]: neutral within noise — `tg128 @ d8192`
       `47.82 vs 47.67 t/s` [-0.3 %], `tg128 @ d16384` `45.11 vs 45.21 t/s` [+0.2 %]; after `0049`+`0056..0066`,
       `d8192` is already within ~2.1 % of `d0` `48.88`! Reverted; remaining lever at depth is skipping the 2nd
       indexer/row-list on verify or fusing Q/K-norm+RoPE+KV-append.)
       **QSA attention at depth, rest**: after 0049 the sparse `flash_attn_tile<256,256,1,8>` rows kernel runs ~69 us on both cards;
       0048 leftover (early exit done in 0050): above ~44.8k context (ncols*4 + 4096 > 48 KB smem) the top-k falls back to the 10-launch radix select.
       Reference designs (ideas only): seppia `gqa_decode_kernel` (BUSL - no code): one warp per q head, 8 values
       per lane (4*lane, 128+4*lane), split-K `eff_splits = min(splits, ceil(slots/16))` with ~2x SMs CTAs, online
       softmax in `ex2.approx`, sigmoid gate fused into the split merge, iterates selected blocks + tail directly (no
       row list). basalt (MIT) `qsa_dec_attn_body_chunk.inc`: 64 selected rows per CTA, all GQA heads' partial sums
       reduce-scattered in one shuffle tree; `qsa_dec_fused_body.inc`: norm + partial M-RoPE + KV append in one kernel.
6. [x] (0061: **DONE** for fused F16 router + late-softmax top-8 [`KG_ROUTER_F16=1`, default ON, `0` disables]: caches
       42 MB/card F16 copy of `ffn_gate_inp` [freed in `buffer_free_buffer`], fuses GEMV + exact softmax-after-top8
       selection skipping 248 `expf`s into 1 launch for `NC=1..4`, all 4 kernels `STACK:0 LOCAL:0`. KLD clean:
       `Mean PPL 1.6210 vs 1.6255`, `Cor 99.77 %`, **`Same top-1 = 100.000 %`** on both `ub=1` and `ub=2`.
       End-to-end: `llama-server` MTP warm mean `54.94 ->` **`56.82 t/s` (+3.42 %, p3 `59.07`)**; `llama-bench` `tg128`
       `43.98 ->` **`44.92` (+2.14 %)**, `pp3` `79.93 ->` **`81.72` (+2.24 %)**, `pp4` `85.94 ->` **`93.31` (+8.58 %)**;
       CLI MTP `p1` `52.47 ->` **`55.77 t/s`** [-1.10 ms/step].
       **Follow-up left open:** fold 257th `shexp` gate row to unblock 0047 MoE-tail epilogue for MTP [-0.4 ms/tok], and
       optionally test Split-Router [128/128 rows] hidden behind `shexp_gate_up`.)
       **Fused F16 router + late-softmax top-8**.
7. [x] (2026-12-18, **NEUTRAL / CLOSED** — implemented idle-SMX L2 prefetch of `hc_down_inject` [2.26 MB `q8r`, immediately
       after `kg_ar_hc_post_rms_norm_f32`] using 12 extra 512-thread CTAs while CTA 0 spins on AR flags, all 6 kernels
       `STACK:0 LOCAL:0`. Alternating `llama-bench tg128`: `KB=0` baseline `48.74 / 48.60` [mean `48.67 t/s`] vs
       `prefetch.global.L2` 768/960/1152 KB `48.44 / 48.63 / 48.51` [-0.1..-0.5 %], `DELAY=500` `48.46`, `ld.global.ca`
       960 KB `48.63 / 48.80` [mean `48.72`, `+0.10 %` noise]. `hc_down_inject` is only ~11 us so warming 960 KB saves
       <= 1.5 us, cancelled by 12-CTA launch + DRAM contention; big `attn_qkv_gate` cannot stay in 1.5 MB L2 across
       4.5 MB of `hc_down_inject + hc_up`. Reverted cleanly.)
       **L2 prefetch during the AR spin**.
8. [x] (2026-12-17, **REFUTED / CLOSED** — `KG_MTP_DEV` tested `CUDA1` K40c and `CUDA0` K40m vs `Meta` 2-card;
       `blk.40` pinned to 1 card cleanly [566 MiB, 3 splits CPU->CUDA1->Meta, 0 ARs], but `p1 n-max 1` `dur(g)` went
       `574.7 -> 569.6 ms` [4.02 -> 3.98 ms/step, 52.39 -> 52.55 t/s, +0.3 %; K40m 52.07] and `n-max 2` `839.7 -> 811.8 ms`
       [+0.75 %], not worth +297 MB VRAM imbalance on CUDA1. **Root cause found:** `blk.40` only has 2 ARs (~36 us), and
       all 17 dense/HC/shexp/`eh_proj` weights [38.25 MB] are `Q5_K` -> `eh_proj` at `NC=8` on accepted steps misses
       `kepler_gemv` [`max_cols=4`] and falls back to slow `mmvq`, while `NC=2..4` `Q5_K` runs 1-col launch loops!
       **Replaced by item 22:** repack `blk.40` dense `Q5_K -> Q8_0 (q8r)` at load time [+27 MB/card, lossless].)
       **Draft head on ONE card**.
9. [x] (0056 + 0057: pp2 30.3 -> 29.6 ms, pp3 42.3 -> **37.8 ms**, pp4 58.5 -> **45.6 ms**; CLI MTP step time -2.31 % on top of 0056's +2.70 %, 6-prompt mean **53.71 t/s**, peak **58.42**) **3-4 token verify**:
       (a) **DONE (0057)**: `kepler_gemv_q8r_t2` (2 threads per q8_0 block = 16 weights = LDG.128, x permanently in
       registers across persistent row groups, 1x exact I2F unpack across NC columns, butterfly warp reduce,
       double-buffered smem, supporting plain/FUSED SCALE+SILU and SwiGLU + MoE-tail gate) + `kepler_gemv_q8r_narrow_t2`
       (eliminates 104-344 B/thread stack spills in `q8r_narrow` at NC=2..4). Dispatched for NC=2..4 (K=256/512/2048/
       4096/8192 + shexp GLU; K=2048 NC=2 on cc 3.5 only); all 18 kernels `STACK:0 LOCAL:0`; `KG_Q8R_T2=0` disables.
       (b) **DONE (0056)**: `kepler_gemv_q6_K_kq<NC,RPW,RB,MINB>` splits K=2048 across 4 warps (20 regs/col for x):
       lm_head NC=2 2868/1915 -> 1880/1859 us (K40m/K40c), NC=3 3602/2479 -> 2502/2446 us; CLI MTP 50.65 -> 52.02 t/s.
       Expert dedup across 3 tokens: only via staging active x columns in smem, <= ~1 ms, later.
10. [x] **Done via 0061 (item 6)** (`ffn_gate_inp` F32 -> F16 cached in VRAM, 84 -> 42 MB/token mirrored).
11. [ ] **Shape autotuner**: every real GEMV shape x config per device (sm_35 vs sm_37) at load, cached to a file;
       replaces hand-written row-count heuristics (configs differ up to 2.2x). Fold in:
       - per-device `mmid` threshold (`kepler_mmid_gemm` is 2.5x slower on K40m than K40c -> GEMV for all batch sizes on K40m);
       - **SMX memory knobs**: 8-byte smem bank mode (`cudaSharedMemBankSizeEightByte`, already +8 % on `q6_K` in 0026)
         and 3 L1/smem splits (`48/16`, `16/48`, `32/32 KB`) for `q8r_t2` and QSA decode;
       - **selective `sm_37` fatbin** ONLY for register-heavy kernels (`q6_K_kq`, `q8r_t2 NC=3..4`, `flash_attn_tile`)
         so K40c (`cc 3.7`) uses its 131K regs / 112 KB smem (already verified neutral on MoE GEMV).
12. [ ] **Prefill**: server `-ub 1024/2048` (grouped MoE GEMM amortizes better; +20-25 % pp on the 8-layer slice), VRAM.
13. [ ] **KV q8_0 / q4_0 for longer context** (48k is the f16 limit): only the 10 attention layers have a growing KV.
       Note: the QSA sparse FA path (0018) requires F16 K/V - check which path runs, may need a q8_0 rows instance.
       Quality reference (basalt `docs/precision/qwen4-35b-a3b.md`, this model): KV int8 vs fp16 KLD +0.0016 chat /
       +0.0006 multilingual, top-1 unchanged. 4-bit: their number (+0.0063 vs int8) is for nvfp4 after a FWHT-256
       rotation, not q4_0 - a q4_0 + FWHT KV would need its own KLD run. FWHT-256 per warp (8 floats/lane, 5 shuffles
       + 3 register butterflies) is plain sm_35 code. K is more sensitive than V (k8v5 0.07165 vs int8 0.07141).
14. [ ] **PLE rows from mapped pinned host memory** (UVA, gathered in-kernel) instead of the CPU get_rows split;
       measure the CPU split first (the disk part is <= ~2 %, RESULTS).
15. [ ] **Tooling**: kprof3 deadlocks with 0046 (gate kernels while an AR is pending) - skip the gate for those
       launches; until then profile with `KG_AR_DEFER=0`. build.sh: add `-DGGML_AVX=OFF` (G1610 has no AVX).
       Spill gate: `cuobjdump --dump-resource-usage` over libggml-cuda.so after a build, fail on any Kepler kernel with
       STACK/LOCAL > 0 that was 0 before (spills silently broke moe-dedup / moe4k V6 earlier).
16. [x] (0058: **DONE** — per-`n_tokens` decode graph cache in `llama_context` + 6-slot LRU meta graph cache & 16-slot lazy LRU `stc_compute` with epoch check; `KG_GRAPH_CACHE=0` disables. `p1 n-max 2 p_min=0.70`: 19.55 -> **45.57 t/s** (2.33x, byte-identical, `graphs reused` 43 -> 126, 4 initial allocs / 0 changed-size reallocs); `llama-server` warm MTP n-max 1: 52.92 -> **54.43 t/s (+2.85 %)**, peak `tg_3s` **60.86 t/s**. Economics of `n-max 2 + p_min` confirmed: even with 0 rebuilds, 2nd draft still runs a 2-card ~5.0 ms draft step BEFORE `p_2 < p_min` discards it, so `n-max 2` still trails `n-max 1` (54.6 vs 57.8 on `p2`) until item 8 puts the draft head on 1 card (~2.5 ms).) **Confidence-gated MTP n-max 2-3**: variable draft-length collapse fixed; re-evaluate n-max 2 + p_min after item 8.
18. [x] (a 0052: +0.8 % MTP; b 0053: +0.44 %; c 0054: +0.96 % - item 18 together ~+2.2 %, RESULTS)
       **Logits D2H under tensor mode (measured, high value)**: `-bs` is off in tensor mode (llama-context.cpp:1766),
       so every step copies the full per-card logits rows to the host (`bench/d2h.cu`, 124160 floats per token per
       card): K40c on the x4 gen2 link 409 / 815 / 1013 us for 1 / 2 / 3 tokens (pageable, 1.2-1.5 GB/s; pinned
       296 / 587 / 878), K40m 196 / 385 / 555 (pinned 80 / 155 / 229). Per MTP step (draft 1 + verify 2) ~1.2-1.8 ms of
       ~37 ms if the two cards copy one after the other (-> ~3-5 %; RESULTS 0036 estimated only ~0.15 ms). The draft
       step is the worst case: with the sketch 99.8 % of the copied 485 KB per card is -inf.
       (a) draft: `kgs_rescore` already holds the 240 exact candidates -> emit {id, logit} pairs (2 KB) instead of
       writing -inf rows; host scatters them into a -inf output buffer (clear the previous ids). (b) verify: per-card
       top-M (M = 0036's prefilter_k, exact under the same sampler conditions) -> pinned buffer, merge on the host.
       Next: deliver {id, logit} through llama's sampled-candidates path (`llama_get_sampled_logits_ith` /
       `_candidates_ith`, `common_sampler::set_logits` builds cur from them) - removes the CPU scan of 248k (~0.18 ms
       per step) too; for verify the per-card top-M must be >= the sampler's prefilter_k (0036 conditions).
       (c) verify (done, 0054): llama registers a request around its logits read (`KG_LOGITS_TOPM=M`); the
       CUDA get hook runs `ktm_part` + `ktm_collect` on each card's slice instead of the copy (exact superset of the
       top M: T = M-th largest of the 15x256 thread maxima, radix-selected on 16 key bits; `bench/ktm.cu`: 0 misses in
       200 random rows, 64-81 candidates for M = 64, 33 / 40 / 49 us for 1 / 2 / 3 rows vs 296 / 587 / 878 us pinned
       D2H on the K40c), rows stay on the device and are copied lazily when anything calls `llama_get_logits[_ith]`
       (or state save / output reorder). New API `llama_get_logits_topk_ith`; `set_logits` uses it when
       prefilter_k <= k_exact, otherwise the full row (lazy fetch, then 64 decodes of plain copies). Checked: 100 % of
       verify rows take the path; temp 0.8 with prefilter_k <= M byte-identical; prefilter_k > M clean fallback.
19. [x] (2026-12-18, **CLOSED**: BF16 audit DONE via `0066` native `kepler_gemv_bf16_t2`; **6-bit/5-bit `hc_*` REFUTED by KLD gate**:
       even 6-bit per-32/128/row on `hc_*` only gave `Mean KLD 0.0236..0.0326` [`PPL +0.08..0.09`, 5x over 0.005], 5-bit gave
       `KLD 0.0609` [`Same top-1 94.4 %`]; `hc_*` must stay 8-bit `q8_0` / `dense_i8`!)
       **Mirrored hc weights & BF16 audit**.
20. [ ] Small kernel items from research v3 (checked): (a) CSA / Harley-Seal reduction of the scorer's 20 POPC per
       group to ~10 - POPC 32/clk vs LOP 160/clk, but each CSA costs ~5 LOP issue slots, so expect issue-bound
       break-even to ~-20 %; try in bench/kgsbp.cu. (b) `__expf` / `__fdividef` sigmoid in the hot glue kernels:
       fewer instructions per warp, changes numerics -> KLD. NOT a gain: masking the 28 redundant lanes of
       `kepler_gemv_q8r_hc_pre` (SIMT - the warp issues expf once for all lanes either way). (c) fatbin 35;37: K40c
       runs sm_35 cubins today (cuobjdump: 171 x sm_35 only), but moeprod with sm_37 code = sm_35 code on the K40c
       (45.9 vs 45.9 us iq4 GLU, q4_K +-1 us): only worth it for register-capped kernels (q6_K st2 ~246 regs?).
17. [ ] **dense_i8: one f32 scale per row** for q8r dense weights (basalt measured int8-row vs Q8_0 on this model:
       dense KLD +0.0035, lm_head +0.0001): -6 % bytes of the q8r weights and no per-32 f16 scale convert in the inner
       loop. Needs re-quantisation from BF16 (not from q8_0) and a KLD run; also a hint for the stage-3 format (scales
       per row or per 128-256 weights).
21. [x] (0062: **DONE**, default ON, `KG_TARGET_SKETCH=0` disables — shares draft 1-bit sign plane `bits`, adds
       Lloyd-Max `bits_lo` [+31.8 MB/card, freed in `buffer_free_buffer`], writes calibrated finite 2-bit logits
       for all rows, exact `q6_K` rescore on top `30*16 = 480`/card [= 960 total]; `bench/sketch2b.cu`: `309 / 489 / 754 us`
       for `NC=1/2/3` vs `1465 / 1880 / 2502 us` `q6_K_kq`, all kernels `STACK:0 LOCAL:0`.
       **KLD (`ub=1` & `ub=2`):** `Mean PPL 1.62146 vs 1.62103` [`Mean ln(PPL/base) = 0.000263`, `Cor = 99.98 %`,
       **`Same top-1 = 100.000 %`**]. **4/4 CLI tests 100 % byte-identical MD5** including `temp=0.8 + top-k=40 +
       top-p=0.95 + min-p=0.05 + repeat-penalty=1.1` [both full-row fallback and 0054 top-M path].
       **Speed:** `llama-bench tg128` `44.84 ->` **`47.48 t/s` (+5.89 %)**, `pp3` `81.58 ->` **`84.05` (+3.03 %)**;
       `llama-server` **plain decode (no MTP)** warm mean **`50.16 t/s`** [first time > 50 t/s without speculation!];
       `llama-server` **MTP `n-max 1`** warm mean `56.82 ->` **`59.14 t/s` (+4.08 %, p3 `61.48`)**;
       CLI MTP `p1` `53.73 ->` **`55.93` (+4.10 %)**, `p2` `56.07 ->` **`58.57 t/s` (+4.46 %)**.)
       **2-bit bit-plane sketch for TARGET `lm_head`**.
22. [x] (0063: **DONE**, default ON, `KG_Q5_Q8R=0` disables — lazily converts dense `Q5_K` `MUL_MAT` weights [the 17 `blk.40`
       mats = 38.25 MB -> ~27 MB/card in `q8r`, freed in `buffer_free_buffer`, `kg_q5_to_q8r_rows` `REG:29 STACK:0`]
       unlocking `q8r`/`q8r_t2`/`q8r_narrow_t2`/`q8r_glu`/`q8r_hc_pre`/`hc_down_inject` fusions and `eh_proj` `NC=8`.
       **Speed (100 % byte-identical MD5):** `p1` `55.95 ->` **`56.57 t/s`** [`dur(g)` `3.97 -> 3.45 ms/call`, `-13.2 %`],
       `p2` `58.67 ->` **`59.46 t/s` (+1.36 %)**; **`llama-server` MTP `n-max 1` warm mean `59.14 -> 60.24 t/s` (+1.86 %,
       p3 `62.47` — first time > 60 t/s average on 2x K40!)**.)
       **Repack `blk.40` (1-layer MTP head) dense `Q5_K -> Q8_0 (q8r)` at load time**.
23. [~] (0068: **SAM + 1-step MTP DONE**, default ON, `KG_MTP_SAM=0` disables, `KG_MTP_SAM_MIN=12` default;
       flat C++ online SAM `kg_sam_drafter` with `prev_end_pos` + cursor lock-on + `n_rs_seq >= 3`:
       verbatim code edit `68.03 ->` **`75.63 t/s` (+11.2 %, peak `tg_3s = 85.15 t/s`, 98.5 % acceptance, 100 % byte-identical MD5)**;
       fresh `srvhash` `p1 59.94`, `p2 61.15`, `p3 62.45` with identical accepted counts `107/112/116`.
       **Open follow-up:** online logistic acceptance calibrator on `logit(q_max)` for `temp = 0.6-0.8`.)
       **Zero-GPU-cost flat C++ Suffix Automaton (`SAM`) + 1-step MTP hybrid + online logistic calibrator**:
       - **Online logistic acceptance calibrator** (`vLLM Adaptive Verification 2026`): `p_hat_i = sigma(w * logit(q_max,i) + b_i)`
         with shared `w` (~0.45-0.59), per-position `b_i`, damped `n/(n+c)`. **MUST use `logit(q_max)` (NOT `q_sampled`)**
         for 100 % lossless distribution at `temp = 0.6-0.8`! Compute `q_max` from `0053`'s 480 sketch cands; gate 2nd MTP
         step (esp. with Dec-7 head, breakeven > 61.3 %).
24. [x] (2026-12-18, **REFUTED / CLOSED** — tested `KG_GDN_SPLIT=0.4375` [`7/9` heads across all 30 GDN layers, MoE/QSA
       `50/50`, plus `PARTIAL=true` `q8r_t2` for `ssm_out` `nb=56/72`, all `STACK:0`, byte-identical MD5 on `p2`] vs `50/50`:
       `tg128` `48.77 -> 47.78` (`-2.03 %`), `pp4` `98.22 -> 94.60` (`-3.69 %`), CLI MTP `p2` `61.29 -> 60.01` (`-2.09 %`),
       `llama-server` MTP `61.95 -> 59.46` (`-4.0 %`), plain `51.99 -> 49.73` (`-4.3 %`). Adding `KG_AR_FMT=1` on `7/9`
       recovered `+1.2..2.1 t/s` [`tg128 48.37`, `p2 60.84`, server MTP `61.52`] — proving `7/9` shifted the critical path
       onto K40c [PCIe x4], because after `0057`+`0064`+`0066` K40m and K40c are already within ~1 % on `q8r`! Reverted.)
       **Asymmetric Tensor Split for GDN / dense only (`7/9` GDN heads = 43.75/56.25 %, MoE stays 50/50)**.
25. [ ] **Additional Kepler microarch, sparsity & format gates**:
       - **[x] (0064: DONE, 100 % bit-exact `max_diff=0.00e+00`) Bit-exact `0x4B000000` int8 -> FP32 dequant** in all
         `q8r` kernels (`u = q ^ 0x80; __uint_as_float(0x4B000000u | u) - 8388736.0f`): replaces 32/clk `I2F` with
         `PRMT + FADD` (93-186/clk) with 0 mantissa loss, 0 VRAM, 0 KLD; `llama-server` plain `50.16 -> 50.78 t/s`
         (+1.24 %), MTP `60.24 -> 60.76 t/s` (+0.86 %, p3 `62.95`), `pp4 95.63`, 100 % byte-identical. (4-bit `0x4B000000`
         for `q4_K`/`q5_K` still open to microbench in `bench/moeprod.cu`.)
       - **Hybrid TMU offload (`tex1Dfetch<float4>` `cudaReadModeNormalizedFloat` + `ld.global.cg`)**: **CRITICAL Kepler
         fact:** `__ldg` and `tex1Dfetch` share the SAME 16 TMUs & 48 KB Read-Only cache, so mixing `tex1Dfetch + __ldg`
         contends! Only `tex1Dfetch` (TEX pipe) + `ld.global.cg` (LSU pipe) avoids contention; only worth testing on
         ALU-bound `NC=3..4` or BC4.
       - **BC4 (`cudaChannelFormatKindSignedBlockCompressed4` / RGTC1) 4-bit experts**: `TLD4` on `cudaTextureType2DLayered`
         (`layer=expert_id` avoids 65536-row limit, 2 rows packed in Y for `RPW=2`, 16 TMU/SMX -> ~80-95 GB/s real, 0 ALU
         unpack); 3-bit linear interpolation over 16 weights is ~3.5-bit SNR -> **CPU KLD simulation first**, drop if KLD > 0.02.
       - **1-hour KLD sparsity gates**:
         - **[x] (2026-12-18, REFUTED / CLOSED) SER** (`ik_llama.cpp` dynamic weak-expert skip `p_i < t * p_top1` in
           `kepler_router_f16_topk8`): `t=0.05` `KLD 0.0056` (`98.4 %`), `t=0.10` `KLD 0.0355` (`95.2 %`, `tg128` 48.69 vs 48.70
           = +0.0 %), `t=0.15/0.20/0.25/0.30` `KLD 0.0665 / 0.1112 / 0.1908 / 0.2424` (`90.5 %` top-1) for only +0.6..0.9 % tg128!
           All 8 Qwen4 experts are load-bearing. Reverted.
         - **LaRoSA** (low priority: ICML 2025 tested dense models at +0.17 PPL, far looser than `KLD < 0.005`, needs
           rotations + K-major repack -> test simple unrotated Top-K 10/20/30 % KLD only, drop if KLD > 0.005).
       - **Shared QSA row list across verify tokens** (`d8192+`, alongside item 5): union or reuse token-0 list to skip
         2nd indexer/top-k and load K/V once across verify queries (KLD gate).
       - **GDN state in FP16 + Stochastic Rounding (SR)** (NOT RTN! Qwen3.5 `arXiv:2611.12127` / SGLang #51531 proved
         FP16/BF16 RTN drifts at 4k-32k, whereas FP16 + integer-hash SR matches FP32; ~-0.25 ms/tok -> secondary after
         lossless GDN kernel fusion).
       - **Split-Router (`128/128` rows)**: **deprioritized / low ROI** — top-8 takes ~9.3 us of 17.5 us, so max GEMV
         saving is ~4-4.5 us/layer, mostly eaten by PCIe exchange + merge launch (< 0.14 ms/tok, < 0.7 %).
26. [x] (0065: **DONE**, default ON, `KG_MOE_TAIL_EPI=0` disables — folded 257th `shexp_gate` row into
       `kepler_router_f16_topk8_kernel` epilogue [0 extra CTAs, `REG:46-48 STACK:0`] + fixed `0047`'s MTP regression by
       coalescing `kepler_gemv_q8r_narrow_t2`'s expert-sum epilogue via 128-512 B smem [all 32 warp lanes coalesced,
       `STACK:0 LOCAL:0`]. Flipped `p2` MTP from `-2.34 %` [58.55 uncoalesced] to **`+1.02 %` (`59.95 -> 60.56 t/s`,
       byte-identical MD5 `cd46cead...`)**; `llama-bench tg128` `47.54 ->` **`48.03 t/s` (+1.03 %)**; `llama-server`
       plain `50.78 ->` **`51.11 t/s` (+0.65 %)**; `llama-server` MTP p2 `59.83 ->` **`60.13`**, p3 peak **`63.05 t/s`**
       [-0.52 ms/step]. Open follow-up: Split-Router [128/128 rows hidden behind `shexp_gate_up`].)
       **Fold 257th `shexp` gate row into `0061` fused F16 router + unblock `0047` MoE-tail epilogue for MTP**.
- Research list (RESEARCH.md section 4, measurements with existing tools): SER threshold KLD (B), pp512 kernel profile
  (D), two-turn server prefix-cache check (E), opthr LOP variant (J).
- Wide-draft speculative (DFlash2 / ngram-mod) is blocked by the verify cost on Kepler (4 tokens = 2x one). Measured:
  ngram-mod hybrid a loss; DFlash2 45 % acceptance at n-max 2, ~1.91 tokens per round vs MTP 1.74, tensor mode
  asserts. Revisit after a 3-token pass <= ~33 ms (item 9); the tensor-mode target-feature assert is the first fix
  then. Owner wants it tried. A slot-powered draft card (P4 / T4 / GTX 1650 class, driver 470; GTX 1060 3GB on hand)
  only after that.

## Stage 1 - hardware, OS & VBIOS (owner-only checklist, never modified autonomously)
- [ ] **Xeon E3-1220 v2 + 16 GB RAM swap** (ASUS P8B WS C206, BIOS 9922; +5-10 % total, enables `--mlock` on PLE to
      eliminate ~1.6 % cold `majflt`):
      - Force PCIe 3.0 in driver 470: add `options nvidia NVreg_EnablePCIeGen3=1 NVreg_EnableStreamMemOps=1` in
        `/etc/modprobe.d/nvidia.conf` (rebuild initramfs) and verify `LnkSta: Speed 8GT/s` in P0 under load via `lspci -vv`.
        Note ASUS P8B WS: black+blue slots are CPU PCIe 3.0 `x16/x0` or **`x8/x8`**; white slot `00:06.0` is PCIe 2.0 `x4`!
      - Kernel/PCIe tuning: add **`mitigations=off pcie_aspm=off pci=pcie_bus_perf`** in GRUB (`pci=pcie_bus_perf`
        safely sets max supported MPS without risking LGA1155 Root Port 128B lockup!). Then via systemd oneshot `setpci`
        on both Root Ports + GPUs: `MRRS=4096B + Relaxed Ordering=ON` (`CAP_EXP+0x08.w=5010:7010`), `ASPM=OFF`
        (`CAP_EXP+0x10.w=0000:0003`); set `MPS=256B` (`CAP_EXP+0x08.w=0020:00e0`) ONLY if `DevCap >= 256B` on BOTH ends!
      - Test `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS` on 470.256.02 + `sm_35` after enabling `NVreg_EnableStreamMemOps=1`.
      - Rebuild binaries with **AVX** after swap (until then keep `-DGGML_AVX=OFF` for Celeron G1610).
      - **470.xx P2P reality:** do NOT rely on `tinygrad` P2P patch (open-kernel Turing+ only); check `nvidia-smi topo -p2p r`
        after Xeon swap (C206 likely stays CNS); main interconnect win comes from **Gen3 `x8/x8`** (4x K40c bandwidth!).
- [ ] **Tesla K40 VBIOS OC / UV** (Kepler BIOS Tweaker v1.27 + `nvflash`, +10-18 % estimated end-to-end; both K40s
      verified today at full `875/3004 MHz` P0 under load, ~53 C in tensor decode):
      - **Own ROM per card & GK180/cc 3.7 warning:** our `K40c` is a rare **GK180/GK210 (`cc 3.7`, 128K regs, 112 KB smem,
        15 SMX)** while `K40m` is **GK110B (`cc 3.5`)**. NEVER cross-flash, NEVER use `--eraseeeprom` or `-6`, NEVER use
        HP OEM BIOS. Open `k40c_orig.rom` in KBT v1.27 and verify all tables + checksum parse cleanly before modifying
        K40c (abort K40c VBIOS edit on any parsing anomaly!). Put GPUs into P08 (`nvidia-smi -ac 324,324`) before flashing.
      - **UV/OC without voltage bump (700 W PSU safe):** keep P00 voltage in stock BC04 corridor (`925-950 mV`), raise
        GPC + SYS + XBAR + L2C clocks synchronously (`875 -> 1000-1050 MHz`, up to `1100 MHz` if silicon permits) and
        GDDR5 `3150-3250 MHz` (`+5-8 %`, strictly `<= +10 %`).
      - **Power & thermal limits:** 700 W PSU (`pp512` draws `210-222 W/card` stock -> cap VBIOS PL `<= 245-250 W`,
        runtime `nvidia-smi -pl 240`), keep **`T < 70 C`**, verify zero `SW Power Cap / HW Slowdown` and byte-identical MD5.
- [x] K40c moved from the PCH x4 to CPU 00:06.0 x4 (2026-12-16, +4.4 % tg, +3 % MTP).


## Done / closed (details in RESULTS.md)
- 2026-12-18: **0070** fuse sibling `K=2048` `q8r`/`q5_q8r` `MUL_MAT`s sharing `x` (`kepler_gemv_q8r_multi` + `kepler_gemv_q8r_t2_multi`, pure scalar `kg_multi_args`, `KG_Q8R_MULTI=1` default ON, `0` disables; fires on all 41/41 groups/GPU = 30 GDN `wqkv_z + beta_alpha` + 11 QSA/MTP `Qcur_full + Vcur + Kcur` = `-52` launches/step; all 6 kernels `STACK:0 LOCAL:0`, K40m `<2,2,8,1>` `REG:61` = 16 blocks/SM): `llama-bench tg128` `49.65 ->` **`50.26 t/s` (+1.23 %, first > 50 t/s!)**, `pp3` `88.34 ->` **`88.98`**, `pp4` `98.64 ->` **`100.27 t/s` (+1.65 %, first > 100 t/s!)**, `llama-server` plain `52.95 ->` **`53.71 t/s` (+1.43 %, peak `53.85`)**, CLI MTP `p2` `64.04 ->` **`64.22 t/s`** (byte-identical), server MTP `p2` `61.63 ->` **`61.94 t/s` (+0.50 %)**; also documented 3 closed Stage 4 experiments (`hc_up+hc_pre` `add_alloc_dep` neutral, `conv1d+GDN` fusion `-0.3..-0.7 %` negative, low-reg streaming GDN mixed `+0.72 %` plain / `-0.24 %` MTP).
- 2026-12-18: **0069** fuse QSA `build_qsa_sel` 11-launch kpool update cluster into 1 kernel (`kepler_qsa_kpool_update_f32_f16<128,4>`, `REG:32 STACK:0`, `-110` launches/step, `KG_QSA_KPOOL_FUSE=1` default ON): `tg128` `48.74 -> 49.61` (+1.79 %), `d8192` `46.73 -> 47.42` (+1.48 %), plain server `53.21 t/s` (+2.35 %), MTP server `61.12 -> 62.07 t/s` (+1.56 %), 100 % byte-identical MD5.
- 2026-12-18: **0068** zero-GPU-cost flat C++ Suffix Automaton (`kg_sam_drafter`) + 1-step MTP hybrid (`KG_MTP_SAM=1` default ON, `KG_MTP_SAM_MIN=12`, `prev_end_pos` + cursor lock-on + `n_rs_seq >= 3` + runtime `rs_cap` clamp): verbatim 512-tok code edit `68.03 ->` **`75.63 t/s` (+11.2 %, peak `tg_3s = 85.15 t/s`!, `327/332 = 98.5 %` acceptance, 100 % byte-identical MD5)**; fresh `srvhash` `p1 59.94`, `p2 61.15`, `p3 62.45` (identical `107/112/116` accepted); CLI `p1`/`p2` byte-identical MD5.
- 2026-12-18: **0067** fix critical `0058` multi-request graph-cache corruption (`src/llama-context.cpp` + `ggml/src/ggml-backend-meta.cpp`): reset `decode_cache` (keeping `slot.sched` buffers allocated) on prefill (`ubatch.n_tokens > 4`) so stale graphs from earlier prompts are never falsely reused (eliminated `r2 p2` 22 % acceptance collapse and `r2 edit` `'$$$$$'` garbage); bump `compute_headroom` `16 -> 64` for `n_rs_seq=3` (`151*16 = 2416` pool overflow); track full bitmask of all `(buf, slot)` in `cg.buf_refs` and evict reused host pointers across `stc_compute` slots.
- 2026-12-18: **0066** exact native BF16 K-split persistent GEMV (`kepler_gemv_bf16_t2`, `K=2048, NC=1..4`, `KG_BF16_GEMV=1` default ON, `0` disables; 0 MB extra VRAM, all 8 kernels `STACK:0 LOCAL:0`, live `max_diff <= 3.8e-6` vs `mmvf`, `Same top-1 = 100.000 %`, byte-identical CLI MTP & server draft/accept): `llama-bench tg128` `48.09 ->` **`48.88`** (peak **`49.06`**), `pp4` **`98.27 t/s`**, **`llama-server` plain `51.11 -> 51.99 t/s`** (r3 **`52.13`**), **`llama-server` MTP `n-max 1` `61.95 t/s` mean** (p3 peak **`64.56 t/s`**!). (Lossy `BF16 -> q8r` rejected after ablation: `ple_key` KLD `0.0104`, `ple_value` KLD `0.0147` / `96.8 %` top-1.)
- 2026-12-18: **0065** 257th `shexp_gate` row in `kepler_router_f16_topk8` + coalesced smem MoE-tail epilogue in `kepler_gemv_q8r_narrow_t2` (unblocks `0047` `KG_MOE_TAIL_EPI=1` default ON for `nt=1..4`, all `STACK:0 LOCAL:0`): CLI MTP `p2` `59.95 ->` **`60.56 t/s` (+1.02 %, byte-identical)**, `tg128` `47.54 ->` **`48.03` (+1.03 %)**, `llama-server` plain `50.78 ->` **`51.11 t/s`**, MTP p2 **`60.13`** / p3 **`63.05 t/s`**.
- 2026-12-18: **0064** bit-exact `0x4B000000` `PRMT+FADD` `int8 -> FP32` dequant (`kg_i8x4_to_f4`) across all `q8r` kernels (`max_diff = 0.00e+00`, 0 VRAM, 0 KLD, 100 % byte-identical): `llama-server` **plain** `50.16 ->` **`50.78 t/s` (+1.24 %)**, **MTP** `60.24 ->` **`60.76 t/s` (+0.86 %, p3 `62.95`)**, `tg128` `47.48 ->` **`47.81`**, `pp4` `93.31 ->` **`95.63 t/s` (+2.49 %)**.
- 2026-12-17: **0063** repack dense `Q5_K` (`blk.40` MTP head) to `q8r` at first use (`KG_Q5_Q8R=1`, default ON, `STACK:0`, ~27 MB/card) + opt-in `KG_MTP_P_NEXT` (`p_1` gate before launching 2nd draft): draft `dur(g)` `3.97 -> 3.45 ms/call` (`-13.2 %`), byte-identical CLI MTP `p1 56.57` / `p2 59.46`, **`llama-server` MTP warm mean `59.14 -> 60.24 t/s` (+1.86 %, p3 `62.47` — first time > 60 t/s average!)**; `KG_MTP_P_NEXT` lifted `n-max 2` `p1 45.55 -> 53.80` / `p2 49.52 -> 55.16 t/s` (still < `n-max 1` on original head).
- 2026-12-17: **0062** 2-bit Lloyd-Max bit-plane sketch for TARGET `lm_head` (`KG_TARGET_SKETCH=1`, default ON; +31.8 MB/card sharing draft sign plane, 480 exact `q6_K` rescored cands/card = 960 total, calibrated finite tail, all kernels `STACK:0 LOCAL:0`; KLD `Mean ln(PPL/base) = 0.000263`, `Cor 99.98 %`, `Same top-1 = 100.000 %`; 4/4 CLI greedy + `temp=0.8/penalties` byte-identical MD5): `llama-bench tg128` `44.84 ->` **`47.48 t/s` (+5.89 %)**, `llama-server` **plain** **`50.16 t/s`** (>50 t/s without MTP!), **`llama-server` MTP** `56.82 ->` **`59.14 t/s` (+4.08 %, p3 `61.48`)**.
- 2026-12-17: **0061** fused F16 MoE router `[2048 x 256]` + late-softmax top-8 (`KG_ROUTER_F16=1`, default ON; 42 MB/card F16 cache, all 4 kernels `NC=1..4` `STACK:0 LOCAL:0`, KLD `Same top-1 = 100.000 %` on `ub=1,2`): `llama-server` MTP warm mean `54.94 ->` **`56.82 t/s` (+3.42 %, p3 `59.07`)**; `llama-bench` `tg128` `43.98 ->` **`44.92` (+2.14 %)**, `pp3` **`81.72` (+2.24 %)**, `pp4` **`93.31` (+8.58 %)**; CLI MTP `p1` `52.47 ->` **`55.77 t/s`**.
- 2026-12-17: **0060** deferred AllReduce `ld.cv` acquire (drops 3rd system fence) + 4 flags + opt-in `KG_AR_FMT=1/2` (LL-64 negative on K40c x4; FP16/BF16 half-wire +0.3-0.5 % end-to-end so default exact F32): `llama-server` MTP warm mean 54.43 -> **54.94 t/s (+0.94 %)**, plain server **46.37 t/s**; all 9 `kg_ar_*` kernels `STACK:0 LOCAL:0`.
- 2026-12-17: **0059** `0058` follow-up (`n_stc_slots = 2` on private compute buffers + `seen_multi_tok` guard): restores `llama-bench tg128` (`42.78 -> 44.02 t/s` vs `43.95` with `gc=0`) while keeping variable-length MTP 2.33x speedup (`45.55 t/s`, byte-identical).
- 2026-12-17: **0058** per-`n_tokens` decode graph cache (`llama_context` + `ggml-backend-meta`): fixes variable draft-length collapse (`p1 n-max 2 p_min=0.70` 19.55 -> **45.57 t/s**, 2.33x, byte-identical); `llama-server` MTP n-max 1 warm mean 52.92 -> **54.43 t/s (+2.85 %)**, peak `tg_3s` **60.86 t/s**.
- 2026-12-17: **0057** q8r_t2 + narrow_t2 multi-column GEMV (NC=2..4, K=256..8192 + shexp GLU, zero spills): llama-bench pp2/pp3/pp4 30.3->29.6 / 42.3->37.8 / 58.5->45.6 ms (+2.3 / +12.1 / +28.3 %); CLI MTP step time -2.31 % (byte-identical p2 56.85->58.29, p5 54.98->56.23; 6-prompt raw mean **53.71 t/s**, peak **58.42**); KLD noise floor (same top-1 98.41 %).
- 2026-12-17: **0056** q6_K lm_head K-split GEMV (NC=1..4): K40m NC=2 2868 -> 1880 us, NC=3 3602 -> 2502 us; CLI MTP 6-prompt mean **50.65 -> 52.02 t/s (+2.70 %)**, byte-identical; tg128 +0.3 %.
- 2026-12-17: **0055** lazy logits record lifetime (`~llama_context` + `buffer_free_buffer` forget hook).
- 2026-12-17: **0053 + 0054** compact draft sketch candidates (+0.44 %) + per-card GPU top-M verify logits (+0.96 %; server 48.81 -> 49.27).
- 2026-12-17: **0052** sparse host read of the sketch head logits (+0.8 % MTP).
- 2026-12-17: **0051** bit-plane MTP sketch scorer (+1 % MTP t/s), top-k k>=ncols path, deferred-AR graph checks.
- 2026-12-17: **0050** top-k early exit when the prefix bin holds exactly k: tg d0 +1.5 %, d8192 +0.7 %.
- 2026-12-17: **0049** FA tile ncols-8 config 32x64 K tile (sparse kernel smem 42.5 -> 17.9 KB, 2 blocks/SM on the
  K40m): tg128 @ d8192 +1.1 %. **0048** one-block radix-16 top-k: tg @ d8192 +6.6 %, server long prompts +3.3 %.
  MTP head graft (Dec-7 head): no gain at n-max 1, stock base model accepts the same - negative. `--lazy-mode`: no-op
  (auto already lazy); n-gram table disk faults <= ~2 % - no hot-row cache. Code review: watchdog copy in the repo
  synced (the rig ran the 2-GPU version), Gitea branch `master` deleted (owner OK).
- 2026-12-16: **0046** deferred AllReduce fused with hc_post + rms_norm (MTP 50.05, first time > 50). **0047** MoE tail
  as shexp down epilogue - opt-in (`KG_MOE_TAIL_EPI=1`, tg +1.1 %, MTP -0.6..-1.3 %). **0045** MoE tail folded into
  the shexp gate kernel (+0.8 %). SASS control words: tooling works, 0 end-to-end. AllReduce without PCIe reads,
  ptxas 10.2: negative.
- Earlier: 0042 GDN decode tail (+1 %), 0041 sketch lm_head for the MTP draft (+2 %), max context 48k (f16 KV),
  verify-pass expert dedup (negative, -3 %), slot move.
- Closed without work: cheaper verify for confident drafts (not exact), `--moe-cache-mib` (experts already in VRAM),
  ncols == 2 specialization (already templated on NC), glue as compact fusions (that is the route taken).

## Stage 2b - seppia (single-model Qwen4 engine for sm_86+; BUSL-1.1: ideas only, no code)
- Taken so far: GDN decode tail (0042), sketch lm_head (0041), MoE tail before the AR (0045). Open from there:
  PLE rows via UVA (queue 14).

## Ceilings per direction (ms per token per card of ~24; "ideal" = the part free or at the physical bound)
| direction | now | ideal | ceiling | realistic |
|---|---|---|---|---|
| layer glue: small ops + launches (stage 4, first item) | ~9 | ~3-4 | ~+25-30 % | +10-15 % |
| dense q8_0 (6-bit format or SASS) | ~5.8 | ~4.2 | ~+7 % | +3-4 % |
| experts (own format or SASS) | ~2.5 | ~1.1 | ~+6 % | +2-4 % |
| AllReduce (slot) | ~2.2 | ~1.0 | ~+5 % | +4-5 % |
| draft head on one card | ~4.5/step | ~3 | ~+4 % | +2-3 % |
| host (Xeon) | ~1.5 | ~0.6 | ~+4 % | +2-3 % |
-> the biggest architectural lever is the graph (glue), not the weight format: experts are 0.57 of 3.0 GB/token.
Gains are in t/s (24 -> 18.5 ms = +30 % t/s, -23 % latency) and overlap (launch overhead sits inside the small ops,
q8r and experts share the GEMV budget): they do not add up.

## Stage 3 - approach change: formats
- [x] (2026-12-18, **REFUTED / CLOSED by KLD gate** — in-place `q8r` simulation of symmetric 6-bit `[-31..31]` & 5-bit
      `[-15..15]` failed `KLD < 0.005` on EVERY subset & group size vs `0065` `q8_0` baseline `PPL 1.6109`:
      `hc_*` 6b/32 `KLD 0.0261`, `hc_*` 6b/128 `0.0236`, `hc_*` 6b/row `0.0326`, `hc_*` 5b/32 `0.0609`;
      trunk-only 6b/128 `0.0287` (`95.2 %` top-1); all-dense 6b/32 `0.0336`, 6b/128 `0.0305`, 6b/row `0.0926` (`92.9 %`).
      Qwen4 dense trunk & `hc_*` MUST stay 8-bit (`q8r` or `dense_i8` per-row f32 scale, item 17); focus shifts to Stage 4 lossless fusion + SAM!)
      Dense `q8_0 ->` linear 6-bit (`q6r_opt`).
- [ ] Experts iq4_xs -> q4_K for the 24 iq4_xs gate/up layers: q4_K GLU is 21 % faster per call (41.8 vs 52.9 us
      K40m, bench/moeprod.cu) despite +6 % bytes; ~-0.27 ms/token on the K40m (~1 %), +~190 MB VRAM per card (less
      context). Needs the BF16 source (re-quantising iq4_xs -> q4_K compounds the error), then KLD vs the current Mix.
      If VRAM is tight, apply **DynaExq / MODE** hot-expert mixed precision (convert only frequently-activated experts
      to `q4_K`).
- [ ] Experts: lossless repack of q4_K / iq4_xs into a layout with fewer integer ops per weight (same size: VRAM has
      no room for larger experts). ~+1-3 %; earlier kernel-level attempts gave nothing (RESULTS: moe4k V3-V6).

## Stage 4 - approach change: kernels below CUDA C
- [ ] **Dependency map first** (before any fusion): dump one layer's graph per device - op, shapes, split vs mirrored,
      AR points, what could stay in registers / shared memory - and mark the fusion islands. ~81 segments per token
      are cut by the AllReduces; the natural island is AR + hc_post + rms_norm + hc_pre (the AR kernel already spins on
      host flags in-kernel, so this is partial cross-layer fusion without a whole-model persistent kernel).
      Target set from the map, not a fixed "2-3 kernels per layer"; ballpark 1255 -> 500-700 kernels per token.
      Incremental islands inside llama.cpp (like 0042 / 0045 / 0046) are weeks, not months: AR + hc_post + norm +
      hc_pre, router + top-k + shexp gate, GDN tails. A standalone Qwen4 engine (basalt's architecture, MIT) instead
      of ggml is the option past ~70 t/s plain - owner's decision, not before stage 3/4 results.
- [ ] **Main architectural lever.** Hand-fused layer glue: everything between two big GEMVs (hc_post + rms_norm + hc_pre + router + top-k +
      shexp gate) in as few kernels as possible; 1255 kernels/token x ~2.2 us + mirrored small ops ~5 ms are the target.
      Island list (research v2, estimates to verify; total 1255 -> ~450-575 launches, -3.1..-4.0 ms d0 / -4.1..-5.0
      d8192 -> ~54-57 t/s plain):
      1. AR bridge x80: AR + hc_post + rms_norm + hc_down_inject (+scale+silu) + hc_up + hc_pre as one kernel of 30
         CTAs x 256 threads (`__launch_bounds__(256, 2)`, target <= 112 regs/thread and <= 24 KB smem/block, `STACK:0`,
         guaranteed co-resident on both cards; monotonic `work_idx` + `phase_done[]` + device-memory `g_epoch` for
         `cudaGraphExec` safety without cooperative launch); producer of the AR input (wo / ssm_out / moe tail) writes the
         staging / LL words itself; strict order: **publish flags -> prefetch 768-960 KB (128B L2-line stride, leaving
         room in 1.5 MB L2 for AR staging/residual/gamma) by CTAs 1..29 -> spin/wait (`ld.global.cv` on 4 flags) by CTA 0**.
         -160 launches, -1.2..-1.6 ms.
      2. Router x40: ffn_gate_inp (F16, queue 10) + softmax + top-8 + renorm + shexp gate row (queue 6) in one
         launch, last-CTA-done selection. -240..-280 launches, -1.1..-1.4 ms; unblocks 0047 for MTP.
      3. QSA x10 (+1 on MTP `blk.40`): **[x] 0069 DONE for `build_qsa_sel` kpool cluster** (`kepler_qsa_kpool_update_f32_f16<128,4>`,
         `REG:32 STACK:0 LOCAL:0`, fuses all 25 nodes / 13 compute ops `FILL -> CONCAT -> SET_ROWS -> GET_ROWS -> CONT -> 3*ADD -> SCALE -> RMS_NORM -> MUL -> ROPE -> SET_ROWS` into one 1-CTA kernel: `-110` launches/step, `tg128` `48.74 -> 49.61` [+1.79 %], plain server **53.21 t/s** [+2.35 %], MTP server `61.12 -> 62.07` [+1.56 %], CLI `p2` `60.29 -> 62.88`, 100 % byte-identical MD5). Remaining in QSA: Q/K norm + M-RoPE + cpy_k / cpy_v + gate (`cpy_scalar + unary_gated`, `fill` weights/keep).
      4. **GDN decode across 30 layers** (building on `0042` epilogue):
         - **[x] 0070 DONE for (a):** fused `wqkv_z + ssm_beta_alpha` (30 GDN layers) AND QSA/MTP `Qcur_full + Vcur + Kcur` (11 layers) sharing `x` (`-52` launches/step, `REG:61 STACK:0`, `tg128` `49.65 ->` **`50.26 t/s`**, plain server **`53.71 t/s`**, `pp4` **`100.27 t/s`**).
         - **[x] (2026-12-18, REFUTED / CLOSED) (b) folding `ssm_conv_state`/`ssm_conv_hist` into `gated_delta_net`:** implemented `gdn_conv1d_silu_scalar` + 4.35 KB smem + `conv_cnt` last-CTA writeback (`REG:54..80 STACK:0`, 30/30 hits), but `tg128` regressed `49.65 -> 49.27..49.49` (`-0.3..-0.7 %`) due to 16x redundant SFU `expf` across CTAs sharing `iq1` + `__threadfence()` + `atomicAdd` costing more than the standalone `11.8 us` `ssm_conv_state_f32` kernel. Also tested low-reg streaming GDN (`KG_GDN_OPT`, `REG:56..84 STACK:0`): `+0.72 %` plain (`50.02 t/s`) but `-0.24 %` MTP (`61.82 vs 61.97`) -> reverted.
         - Remaining in Island #4: PLE glue (~23 micro launches) + UVA PLE rows + GPU-resident plain token loop (`NVreg_EnableStreamMemOps=1`). (GDN state FP16 ONLY with integer-hash SR.)
      Kepler has no cooperative launch / grid barrier; safe pattern for a persistent glue kernel (basalt
      `hc_fused_kernel.cuh`, MIT, verified): one monotonic work queue in dependency order (down items, up slices,
      router rows, top-k), CTAs claim items with atomicAdd and wait only on items with lower numbers - those are
      already claimed by resident CTAs, so it cannot deadlock even with one resident block; epoch tag, counters reset
      at exit.
- [~] **Low priority** (experts are ~3.6 ms/token on the K40m, issue-bound; ctrl bits gave 0 end-to-end; ceiling ~+5-7 %
      for weeks of fragile two-ISA assembly - after the glue islands). Why ctrl-only patching gave 0 % end-to-end
      (Zhang et al., PPoPP'17 / KeplerAs): raising GK110 FFMA from 127.5 to 186.4 ops/clk/SMX requires phase-shifted
      dual-issue across 128 private + 64 shared FP32 cores, 8-insn loop alignment (`1-2-2-1` in 7-insn window), and
      manual register bank coloring (6 operand reads across 4 banks) + ~49/210 insns to hide LDS/LDG latency.
      Start by reading the SASS of the current q4_K / iq4_xs GEMV before writing any. Tool: KeplerAs (check sm_35 AND
      sm_37 round-trip first). Expected +2-4 %, weeks of work.

## Ruled out (details in RESULTS.md)
- K80 as a 3rd/4th tensor-split device: down_exps K=512 = 2 q4 blocks (no 4-way split), 770 W on cards vs 700 W PSU,
  no fast slot. Better used for auxiliary models elsewhere.
- GK110 Dynamic Parallelism: child launch from GPU costs ~5-15 us (up to 95 us) vs ~1.7-2.9 us per CUDA Graph node.
- Experts in 8 bit (no VRAM, no gain); fewer active experts (quality); F16/BF16 AllReduce wire (accuracy).
- The stock unsloth quant as the serving model (tg 27.5 vs 44.5: its IQ4_XS experts miss our kernels; acceptance same).
