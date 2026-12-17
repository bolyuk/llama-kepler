# Plan: everything the two K40s can give for Qwen4-35B-A3B

Single-model project: anything that only helps this model is in scope (custom formats, hand-fused kernels, SASS).
Targets: 50 t/s first (owner, 2026-12-16; reached with MTP), then as far as the hardware goes. Numbers and negatives:
RESULTS.md. Work through the queue without asking between items (owner); push after each finished item.

## Status (2026-12-17, patches up to 0056)
- Config: `-sm tensor -ts 50/50 -fa 1`, MTP `--spec-type draft-mtp --spec-draft-n-max 1`, env `KG_MTP_SKETCH=1`,
  original MTP head (the unsloth Dec-7 head does not help n-max 1). K40m CPU x16, K40c CPU 00:06.0 x4, Celeron G1610.
- llama-bench tg128 44.8 (d0), 42.85 (d8192, 0048-0050); pp512 ~245-250. CLI MTP **52.02** (6-prompt mean after 0056; 46.7-56.7 per prompt).
  llama-server MTP: 46-49 short prompts, 48-50 on 4-8k-token prompts (summaries); n-max 2 ~40, n-max 3 ~33.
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
4. [ ] **LL-style AllReduce** (NCCL "LL" idea): 8-byte {value, token} words, the peer polls the data itself - no flag
       write + fence, one PCIe round trip instead of two. Decode AR 8 KB -> 16 KB on the wire, latency-bound anyway.
       Est. 2-4 us of ~18 us per AR x 80 = ~1 %. Same exchange helper as 0046, so do it together with item 3.
5. [ ] **QSA attention at depth, rest**: after 0049 the sparse `flash_attn_tile<256,256,1,8>` rows kernel still reads
       ~2.1k listed K/V rows (~1 MB per device per layer) at ~10-20 GB/s, ~1 ms per token per device from 2k context.
       Decode-specific rows kernel (8 GQA heads x 1 query, rows streamed with 128-bit loads, more KV splits per SM).
       Also limits pp at depth. 0048 leftover (early exit done in 0050): above ~44.8k context (ncols*4 + 4096 > 48 KB smem) the top-k falls back to the 10-launch radix select.
       Reference designs (ideas only): seppia `gqa_decode_kernel` (BUSL - no code): one warp per q head, 8 values
       per lane (4*lane, 128+4*lane), split-K `eff_splits = min(splits, ceil(slots/16))` with ~2x SMs CTAs, online
       softmax in `ex2.approx`, sigmoid gate fused into the split merge, iterates selected blocks + tail directly (no
       row list). basalt (MIT) `qsa_dec_attn_body_chunk.inc`: 64 selected rows per CTA, all GQA heads' partial sums
       reduce-scattered in one shuffle tree; `qsa_dec_fused_body.inc`: norm + partial M-RoPE + KV append in one kernel.
6. [ ] **Shexp gate g as a 257th router row** (same x, F32): makes 0047 cheap enough for MTP; reduction order changes
       -> KLD / PPL check instead of byte identity. Router top-8 without 8 dependent rounds: rank counting
       (rank(e) = #{p_f > p_e} + #{f < e, p_f == p_e}, one pass of 256 broadcast smem reads per thread, identical to a
       stable descending sort) vs the one-warp kernel's 9.3 us. Note: basalt's `router_top10.cu` header describes this
       but its code went back to k block-argmax passes - measure, don't assume.
7. [ ] **L2 prefetch during the AR spin**: issue `prefetch.global.L2` for the next big MUL_MAT's first ~1 MB while
       the fused AR kernel waits (~10 us per AR), large weights only (not hc_*, router, narrow q8r).
8. [ ] **Draft head on ONE card** instead of tensor split (no ARs for a 1-layer head, its own KV on that card):
       draft step ~4.5 -> ~3 ms, ~+2-3 % with MTP.
       Without duplicating lm_head: keep the full-vocab 1-bit sketch (64 MB) on the draft card, score all 248k rows
       there (~300+ us), send h (8 KB) + the candidate ids of the other half to the peer; both cards rescore their
       candidates on their own lm_head half and return {id, logit} (item 18).
9. [ ] **3-4 token verify**: dense q8r GEMV with 3-4 columns 2.5x slower than 2 (228 vs 91 us, attn_qkv_gate): every
       2-row block re-reads x (NC x 8 KB) -> L2-bound; fewer blocks with more rows (`KG_Q8R_MC_CFG`). Gate for MTP
       n-max 2 (the Dec-7 head makes n-max 2/3 accept 60-64 % / 50-54 %; needs per-token verify cost down ~20 %)
       and for wide drafts (DFlash2, below).
       Breakdown + designs (Gemini research v2, 2026-12-17; numbers to re-measure): verify(3) - verify(2) = +11.3 ms =
       dense q8r +6.3 (NC=3 kernel: q[8][2] + xv + acc ~150-170 regs, int8->float unpacked once per column, x re-read
       from L2 ~18 MB per attn_qkv_gate) + lm_head +1.8-2.2 (`kepler_gemv_q6_K_st2` only for ncols == 2,
       kepler-gemv.cu:2499 - NC=3 falls back to the old q6_K mc kernel; st2 itself reported at 246 regs -> 8 warps/SM on
       the K40m, check with cuobjdump) + experts +3.7 + rest +0.7.
       (a) `kepler_gemv_q8r_mc` (open): 4 threads per q8_0 block (8 weights = one LDG.64 each) or 2 threads per block (16 weights = LDG.128), x for all NC columns in
       registers for the whole kernel, persistent CTAs in RB-row batches, each weight
       unpacked once for all columns; target ~54-60 regs (32 warps/SM on the K40m), attn_qkv_gate NC=3 ~75-85 us vs
       146 / 109 (K40m / K40c), also speeds NC=2. (b) **DONE (0056)**: `kepler_gemv_q6_K_kq<NC,RPW,RB,MINB>` splits
       K=2048 across 4 warps (20 regs/col for x, persistent CTAs, butterfly warp reduce, double-buffered smem): lm_head
       NC=2 2868/1915 -> 1880/1859 us (K40m/K40c), NC=3 3602/2479 -> 2502/2446 us; CLI MTP 6-prompt mean 50.65 ->
       **52.02 t/s (+2.70 %)**, all 6/6 byte-identical; tg128 43.76 -> 43.88. Expert dedup across 3 tokens:
       only via staging active x columns in smem, <= ~1 ms, later.
10. [ ] **Router `ffn_gate_inp` f32 -> f16** (84 -> 42 MB/token, mirrored), KLD check.
11. [ ] **Shape autotuner**: every real GEMV shape x config per device (sm_35 vs sm_37) at load, cached to a file;
       replaces hand-written row-count heuristics (configs differ up to 2.2x). Fold in the per-device mmid threshold:
       `kepler_mmid_gemm` is 2.5x slower on the K40m than on the K40c in prefill - GEMV for all batch sizes on the K40m.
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
16. [ ] **Confidence-gated MTP n-max 2-3** (seppia idea): draft the next token only while the product of the draft's
       peak probabilities stays >= tau (seppia: tau 0.65, peak prob from the top-8 logits, up to 6 steps). Our draft
       logits are exact for the 240 sketch candidates (-inf elsewhere), so the peak probability is free. llama.cpp's
       MTP drafter already stops at `--spec-draft-p-min` per step (default 0 - all earlier n-max 2/3 runs were
       ungated); first measure p_min 0.6-0.9 at n-max 2/3 and p_min on the first draft at n-max 1 (skips the 2-token
       verify for unconfident drafts), then a cumulative variant if per-step looks promising.
       **Measured 2026-12-17 (RESULTS): gated n-max 2/3 collapses to 18-25 t/s.** Cause chain (research v2, matches
       the code): `llama_context::gf_res_prev` has 2 slots and every verify size shares slot [1]; a different
       n_tokens fails `can_reuse` -> build_graph 3.6 ms + `ggml_backend_sched_alloc_graph` 49 ms (6741 nodes, tensor
       mode, RESULTS 0037) -> new gf uid -> ggml-backend-meta.cpp:2216 keeps ONE uid and flips `stc_compute[0/1]`,
       re-splitting 81 subgraphs x 2 GPUs -> new nodes[0]/uid per subgraph -> CUDA graph warm-up reset (eager 1255
       launches, then re-instantiation). Sum ~95-105 ms per ~2 tokens = the measured 18-22 t/s.
       Fix (prerequisite): cache per small n_tokens in both places - llama_context: `decode_cache[k]` for
       n_tokens <= 4 && n_outputs > 0, each with its own `llm_graph_result` AND its own `ggml_backend_sched` reserved
       for k tokens (one sched keeps only the last plan; ~10-25 MB compute buffer per card each); meta backend: a small
       uid-keyed cache (uid, subgraphs, stc slot) with N stc_compute slots instead of one uid + 2 slots. ggml-cuda's
       `cuda_graphs` map (key nodes[0]) then holds 81 x 3 graphs. Also removes the draft context's 1 vs 2..3 rebuilds. Economics even then: a 2nd draft costs ~11 ms verify + ~4.5 ms draft now (~55 t/s
       marginal vs ~50 average, so +1-3 % at best); it pays only after items 8 and 9 (~7-8 ms -> +10-15 %).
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
19. [ ] **Mirrored hc weights first in the format work**: hc_down_inject (80 x 8192 x 260) + hc_up (80 x 256 x 8192)
       in q8_0 are ~359 MB read by EACH card per token (of ~1.7 GB; RESULTS: hc_down 1.4 + hc_pre 1.0 ms mirrored),
       twice the per-card gain per bit of split weights. They feed the hc gates (sigmoid), maybe tolerant: KLD of
       q6_K / q5_K for hc_* only (requant from the BF16 source if available). Also audit the ~70 MB of BF16 per token
       (which 2D tensors; Kepler has no BF16 GEMV path -> q8_0/q8r if KLD allows).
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
- Research list (RESEARCH.md section 4, measurements with existing tools): SER threshold KLD (B), pp512 kernel profile
  (D), two-turn server prefix-cache check (E), opthr LOP variant (J).
- Wide-draft speculative (DFlash2 / ngram-mod) is blocked by the verify cost on Kepler (4 tokens = 2x one). Measured:
  ngram-mod hybrid a loss; DFlash2 45 % acceptance at n-max 2, ~1.91 tokens per round vs MTP 1.74, tensor mode
  asserts. Revisit after a 3-token pass <= ~33 ms (item 9); the tensor-mode target-feature assert is the first fix
  then. Owner wants it tried. A slot-powered draft card (P4 / T4 / GTX 1650 class, driver 470; GTX 1060 3GB on hand)
  only after that.

## Stage 1 - hardware
- [ ] Xeon E3-1220 **v2** swap (pending, confirmed v2): board ASUS P8B WS (C206), BIOS 9922 (2019) already runs the
      Ivy Bridge Celeron G1610, so the v2 boots. G1610 is PCIe 2.0 only; with the v2 the CPU lanes can train gen3 if the
      board allows it (ASUS sold C206 boards as "PCIe 3.0 ready" with IVB - verify `LnkSta` of both K40s as root after
      the swap). AR is mostly latency (flags 7.7 of ~21 us at 8 KB): gen3 saves ~0.3-0.5 ms/token; with 4 cores + AVX
      for the host dispatch +5-10 % in total (upper bound). Then: build with AVX again, redo runtime settings,
      re-measure host part + MTP.
- [x] K40c moved from the PCH x4 to CPU 00:06.0 x4 (2026-12-16, +4.4 % tg, +3 % MTP). x8/x8 bifurcation untested
      (cooling).


## Done / closed (details in RESULTS.md)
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
- [ ] Dense q8_0 -> own linear 6-bit format (4 weights in 3 bytes, one fp16 scale per group, no K-quant scale
      hierarchy), repacked at load or offline. -0.47 GB/token, ~+3-4 %, +0.45 GB VRAM per card for context.
      Gate: KLD vs q8_0 (expect ~0.001-0.003) and microbench >= +10 % over q8r on attn_qkv_gate.
- [ ] Experts iq4_xs -> q4_K for the 24 iq4_xs gate/up layers: q4_K GLU is 21 % faster per call (41.8 vs 52.9 us
      K40m, bench/moeprod.cu) despite +6 % bytes; ~-0.27 ms/token on the K40m (~1 %), +~190 MB VRAM per card (less
      context). Needs the BF16 source (re-quantising iq4_xs -> q4_K compounds the error), then KLD vs the current Mix.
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
         CTAs x 256 threads (2 per SM = guaranteed co-resident on both cards -> global-counter barriers between phases
         are safe without cooperative launch); producer of the AR input (wo / ssm_out / moe tail) writes the
         staging / LL words itself; during the 10-18 us spin CTA 0 loads residual + gamma, CTAs 1..29 prefetch ~1.1 MB of
         hc_down_inject weights into L2. -160 launches, -1.2..-1.6 ms. Note 2026-12-17: loads placed before the flag
         publish made the fused AR kernel 0.3-0.5 % slower - publish first, then load, then wait.
      2. Router x40: ffn_gate_inp (F16, queue 10) + softmax + top-8 + renorm + shexp gate row (queue 6) in one
         launch, last-CTA-done selection. -240..-280 launches, -1.1..-1.4 ms; unblocks 0047 for MTP.
      3. QSA x10: `build_qsa_sel` runs a per-kpool loop of ggml_add launches on a 512-byte vector (12-25 micro launches
         per layer) -> one kernel; Q/K norm + M-RoPE + cpy_k / cpy_v + gate in one kernel (basalt qsa_dec_fused idea);
         with queue 5. -230..-350 launches, -0.5 (d0) / -1.5 ms (d8192).
      4. GDN wqkv_z + ssm_beta_alpha_cat (same input) in one launch; PLE glue (~23 micro launches per PLE layer) in
         1-2 kernels. -50..-100 launches, -0.3..-0.5 ms.
      Kepler has no cooperative launch / grid barrier; safe pattern for a persistent glue kernel (basalt
      `hc_fused_kernel.cuh`, MIT, verified): one monotonic work queue in dependency order (down items, up slices,
      router rows, top-k), CTAs claim items with atomicAdd and wait only on items with lower numbers - those are
      already claimed by resident CTAs, so it cannot deadlock even with one resident block; epoch tag, counters reset
      at exit.
- [~] **Low priority** (experts are ~3.6 ms/token on the K40m, issue-bound; ctrl bits gave 0 end-to-end; ceiling ~+5-7 %
      for weeks of fragile two-ISA assembly - after the glue islands). (2026-12-16: KeplerAs fixed + ctrl-only patcher in bench/sass; ctrl bits give +25 % on synthetic int/FFMA loops, +-3 % per real GEMV, 0 end-to-end; hand rewrite not started) SASS for the hottest kernels (MoE GEMV q4_K + iq4_xs, maybe q8r): the remaining ~35 % issue loss is ptxas
      scheduling / dual-issue / register banks / control words, not reachable from CUDA C or inline PTX.
      Start by reading the SASS of the current q4_K / iq4_xs GEMV (dependency chains, dual-issue pairs, bank
      conflicts) before writing any. Tool: KeplerAs (Zhang et al., PPoPP 2017, GK110 / sm_35 SGEMM near peak). First: check it builds and
      round-trips our cubins on sm_35 AND sm_37 (K40c), else this stage is dead. Expected +2-4 %, weeks of work.

## Ruled out (details in RESULTS.md)
- K80 as a 3rd/4th tensor-split device: down_exps K=512 = 2 q4 blocks (no 4-way split), 770 W on cards vs 700 W PSU,
  no fast slot. Better used for auxiliary models elsewhere.
- Experts in 8 bit (no VRAM, no gain); fewer active experts (quality); F16/BF16 AllReduce wire (accuracy).
- The stock unsloth quant as the serving model (tg 27.5 vs 44.5: its IQ4_XS experts miss our kernels; acceptance same).
