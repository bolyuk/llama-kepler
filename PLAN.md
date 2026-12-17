# Plan: everything the two K40s can give for Qwen4-35B-A3B

Single-model project: anything that only helps this model is in scope (custom formats, hand-fused kernels, SASS).
Targets: 50 t/s first (owner, 2026-12-16), then as far as the hardware goes. Current state and numbers: RESULTS.md.

## Limits (per token, `-sm tensor -ts 50/50`)
- Weights read: 3.0 GB/token (`bench/ggbytes.py`): dense q8_0 1.86 GB, experts 0.57 (8 of 256), lm_head q6_K 0.42,
  f32 router 0.08, bf16 0.07. Per card ~1.7 GB (hc + router are mirrored).
- Read ceiling 260 GB/s per card (`bench/bw.cu`, ECC off) -> **~6.6 ms/token, ~150 t/s: physical bound**, unreachable.
- Kepler bound for 4-bit weights is the integer unpack, not DRAM: below ~6 bits time scales with the number of
  weights, not bytes. q8r runs at 190-215 GB/s, q4_K/iq4_xs MoE GEMV at 100-130 GB/s (~65 % of what the op mix allows).
- Realistic floor with the current structure: ~18 ms/token -> ~55 t/s plain, ~60-63 with MTP n-max 1.
  Past that only with the "approach change" stages below (~13-14 ms -> ~70 plain / ~80 MTP).

## Stage 1 - hardware (pending the Xeon E3-1220)
- [ ] Xeon swap, PCIe 3.0 if it is a v2 (K40 is gen3-capable); redo runtime settings, re-measure host part + MTP.
- [ ] K40c from the PCH x4 (00:1c.0) to CPU lanes (free CPU port 00:06.0 x4, or x8/x8 bifurcation if the board
      enumerates 00:01.1). AllReduce ~28 us -> ~12-15 us. Check K40c/K40m temperatures in the new slot.
- Expected: +5-8 %.

## Stage 2 - software, current structure (each +1-4 %)
- [ ] 3-4 token verify: dense q8r GEMV with 3-4 columns 2.5x slower than 2 columns (228 vs 91 us, attn_qkv_gate).
      Cause: every 2-row block re-reads x (NC x 8 KB) -> L2-bound; fewer blocks with more rows (`KG_Q8R_MC_CFG`).
      Then MTP n-max 2 with confidence-gated second draft.
- [~] (superseded by the pruned exact lm_head below) Draft lm_head on a frequency-ranked vocab subset (mirrored small tensor + id map, no concat under the meta
      backend). Rank from real EN/RU/code generations, keep Cyrillic.
- **Next, in this order (owner, 2026-12-16):**
  1. [x] (patch 0046: MTP 49.55 -> 50.05, tg +1-1.8 %) AllReduce epilogue fusion: AR + hc_post_rms_norm in one kernel (80 boundaries per token; the AR kernel
         already spins on the peer's flags, the 4-block norm runs in it after the sum). -80 launches + ~5-8 us
         kernel time per token. Hard part: the AR lives in the meta backend, the epilogue has to go through its
         interface. Partial: patch 0040 splits hc_post per HC stream when buffers do not alias (+1 %).
  2. [~] (patch 0047, opt-in: tg +1.1 %, MTP -0.6..-1.3 %; gate-in-router variant left) Shexp tail as the `q8r_narrow` epilogue: fold `k_moe_shexp_tail` (0045) into the shexp down GEMV.
         -40 kernels/token, simpler, smaller gain.
  3. [ ] Then the GEMV load-latency hypothesis (external review): measure production q45_K / iq4_xs GB/s on real
         Qwen4 shapes vs a read-only kernel (old NOCOMP ~25 us vs V3 ~40 us), regs/spills and loads in flight per
         SM on K40m and K40c. Gap > ~15 % -> dependency graph LDG -> unpack -> FFMA and a hand-reordered SASS of
         one kernel (needs KeplerAs grammar for LDG.E.T/.128.T, IADD32I.CC, TEXDEPBAR or an ELF instruction
         reorderer); then Q4_K vs Q6_K load scheduling, register allocation, a GK110-specific GEMV layout.
         Small gap -> close with numbers.
- **External code review of 2768536 (Gemini, 2026-12-17), checked against the code:**
  - [ ] 0041 `kgs_score` (MTP sketch): ~365 us vs ~122 us DRAM floor (31.8 MB per card). The 40 KB nibble LUT
        T[K/4][16] allows 1 block/SM on the K40m and bank-conflicts on its 512 lookups per row. Idea: quantise x into
        4-5 bit planes (~1.25 KB smem, warp broadcast, no conflicts), score = sum_b 2^b * popc(w & xplane[b]) with
        precomputed popc(w); POPC is 32 weights per instruction -> compute ~80-95 us, DRAM-bound ~130-160 us:
        ~-0.2 ms per draft on both cards. Accuracy: plane quantisation of x changes the sketch ranking -> acceptance A/B.
  - [ ] 0041 bug (confirmed): `kgs_cache` cudaMallocs ~32 MB per card with no forget hook in buffer_free_buffer
        (q8r has `ggml_cuda_kepler_q8r_forget`) -> stale entries / leak on model reload in one process (server reload).
  - [ ] 0046: while warp 0 spins on the PCIe flags (~10-18 us), the other warps of `kg_ar_hc_post_rms_norm_f32` idle;
        post/expf, the residual (32 KB) and gamma (32 KB) do not depend on the peer -> compute / load them in the wait.
  - [ ] 0046 (confirmed, allreduce.cuh:90): third `__threadfence_system()` after the spin loop in all threads; nothing
        was written to sysmem after the flag -> a `ld.cg` / `__threadfence()` before reading the peer data suffices.
  - [ ] 0046 edge cases (confirmed): `graph->ar_prefix` is a bool - replay does not check that the pending AR is the
        same tensor / ctr (pd.t->data, pd.a.ctr) as at capture; `ggml_cuda_ar_pipeline_free` does not clear
        `g_ar_pending[dev]` (stale pending after a pipeline re-init).
  - [ ] 0018: the QSA sparse FA path requires type_K == type_V == F16 (fattn-tile.cuh) -> the quantized-KV item
        (-ctk/-ctv q8_0) loses the sparse instance; check which path runs before measuring.
  - [ ] 0048: early exit when the chosen digit's count == remaining rank (then every key with the prefix is taken;
        compaction must compare the masked prefix); above ~44.8k context (ncols*4 + 4096 > 48 KB smem) it falls back
        to the 10-launch radix select silently - a two-level variant (keys in registers / global) if long context matters.
  - [x] Repo drift: tools/gpu-watchdog.sh was the 1-GPU version (on 2 cards `cut -f2` gives 2 lines and the `-ge`
        test errors -> no kill). The service on the rig runs /usr/local/sbin/gpu-watchdog.sh = the 2-GPU version
        (hottest card), so the rig was protected; repo copy synced 2026-12-17.
  - [ ] Repo drift: build.sh lacks `-DGGML_AVX=OFF` (Celeron G1610 has no AVX; the rig build itself is fine);
        Gitea branch `master` is a stale 26-commit-behind leftover of `main` - delete only with the owner's OK.
- **External ideas (Gemini, 2026-12-16), checked against RESULTS:**
  - [ ] Per-device `KG_ID_GEMV_MAX` / mmid config: `kepler_mmid_gemm` is 2.5x slower on the K40m (cc 3.5) than on the
        K40c (cc 3.7), the K40c waits in the AR. Try GEMV for all batch sizes on the K40m, mmid above 256 only on the
        K40c. Prefill only (decode / 2-token verify already use the GEMV). Cheap; fold into the shape autotuner.
  - [ ] Shexp gate g as a 257th row of the router GEMV (same x, F32): makes 0047 cheap enough for MTP; reduction
        order changes -> KLD / PPL check instead of byte identity.
  - [ ] Profiling with 0046 on: kprof3's per-launch gate kernels deadlock with the deferred AR; teach kprof3 to skip
        the gate for kernels launched while an AR is pending (or time ARs untimed), else profile with KG_AR_DEFER=0.
  - [ ] LL-style AllReduce (NCCL "LL" protocol idea, from an external web review): today a block writes its data,
        __threadfence_system, writes a flag; the peer spins on the flag, then reads the data = two dependent PCIe round
        trips after the fence. With 8-byte {value, token} words the peer polls the data itself (the token tells it is
        fresh): no separate flag write/fence, one round trip. Decode AR is 8 KB -> 16 KB on the wire, latency-bound
        anyway. Est. 2-4 us of ~18 us per AR x 80 = ~1 %. Fits the 0046 kernels (both use the same exchange helper).
  - [x] (2026-12-17, negative for n-max 1: acceptance unchanged, n-max 2/3 +4/+13 % but still far below n-max 1;
        stock base model accepts the same, so abliteration is not the cause; RESULTS "MTP head") MTP head version (external web review): Unsloth's Qwen4 page reportedly says "Dec 8
        update: new official Qwen MTP, 15-20 % faster", reference acceptance 0.89 at n-max 1 (base model), MTP head
        Q5_K ~0.59 GB for IQ4/Q4 class quants. Ours: nextn tensors Q5_K, 82 % CLI / 75-89 % server; no provenance in
        the GGUF (no date / source keys). Get the new nextn tensors (owner OK for the download), graft only
        `blk.N.nextn.*` (same shapes) into a copy of our file, A/B acceptance and t/s. Caveat: the head is trained on
        the base model, our target is abliterated - part of the gap may be that, not the head version.
  - [x] (2026-12-17: no-op, auto already lazy-reads it; disk faults cost <= ~2 %, hot-row cache not worth it; RESULTS)
        `--lazy-mode on` (exists in our build: "on-demand reading of certain tensors, e.g. per-layer embeddings"):
        our n-gram table `per_layer_token_embd` is IQ4_NL 10.7 GiB inside the 33 GB file, RAM 3.8 GB. A/B tg and
        major faults per token, server restart needed. Then a hit histogram on real chats: if a hot subset of ~2 GB
        covers most lookups, pin it (mlock / VRAM rows) - same idea as the frequency-ranked lm_head subset.
  - [ ] KV q8_0 / q4_0 for longer context: only the 10 attention layers (every 4th) have a growing KV; external
        report: 1M context ~16 GiB q8 / ~8 GiB q4, q4_0 passed needle tests to ~940k. Check FA with quantized KV on
        Kepler (speed), then -c 64k-128k on 0.5 GB free per card.
  - [-] `--moe-cache-mib` (expert cache in VRAM for CPU-offloaded experts): all our experts are in VRAM already.
  - [x] (2026-12-17, patch 0048: tg @ d8192 +6.6 %, server long prompts +3.3 %) Long-context decode: server tg falls from 47-49 (short) to 41-42 by ~2-3k context, then stays flat up to 32k
        (sparse attention budget ~2048 tokens plausibly explains the plateau). All our benches run at depth 0:
        `llama-bench -d 2048/8192/16384` to see the attention / sparse-index cost per token, then optimise that path.
  - [x] (measured 2026-12-17: 3-7 faults / token on new text, <= ~2 %; see --lazy-mode item) per_layer_token_embd (the n-gram embedding, ~20B params) stays in the mmap on a 3.8 GB RAM host: cold rows
        hit the disk. Measure major faults per token in the server; options: more RAM, or a hot-row cache in VRAM.
  - [ ] QSA attention at depth (from the 0048 profile): `flash_attn_tile<256,256,1,8>` rows kernel reads ~2.1k listed
        K/V rows (~1 MB per device per layer) in 97 us on the K40m (grid 15 = 1 block/SM by occupancy) / 69 us on the
        K40c (grid 30): 10-15 GB/s, ~1 ms per token per device from 2k context on. Options: more KV splits per SM
        (smaller blocks), a decode-specific rows kernel (8 GQA heads x 1 query, K/V rows streamed with 128-bit loads),
        or fattn-vec with the row list. Same kernel also limits pp at depth.
  - [ ] L2 prefetch of the next big GEMV during the AR spin: the fused AR kernel (item 1) idles ~10 us per AR on PCIe
        flags; issue `prefetch.global.L2` for the next MUL_MAT's first ~1 MB there, only for large weights (not hc_*,
        router, narrow q8r). RESEARCH "weight prefetch during glue", smaller variant.
  - [~] Glue as two compact fusions instead of one monolith (hc_post + norm + hc_pre / router + top-k + shexp gate):
        this is already the route taken (hc_post+norm, hc_up+hc_pre, 0045, item 1); router + top-k + shexp gate is
        the remaining cluster.
  - [~] ncols == 2 specialization: the GEMV kernels are already templated on NC (2-column body is its own
        instantiation, no runtime branches for 3-4).
  - [-] Cheaper verify for confident drafts (skip small ops on the 2nd token): not exact, the verify must equal the
        normal forward; no.

- [ ] Router `ffn_gate_inp` f32 -> f16 (84 -> 42 MB/token, mirrored), KLD check.
- [ ] Shape autotuner: at model load time every real GEMV shape x config (per device, sm_35 vs sm_37), best one cached
      to a file; replaces hand-written row-count heuristics (configs differ up to 2.2x on the same op).
- [ ] Draft head on ONE card instead of tensor split (no ARs for a 1-layer head; its own KV on that card):
      draft step ~4.5 -> ~3 ms, ~+2-3 % with MTP.
- [ ] Prefill: server `-ub 1024/2048` (grouped MoE GEMM amortizes better; +20-25 % pp on the 8-layer slice), VRAM check.

- Slot move done 2026-12-16 with the Celeron: K40c on CPU 00:06.0 x4 (+4.4 % tg, +3 % MTP, RESULTS). x8/x8 untested (cooling).

## Stage 2b - ideas from seppia (single-model Qwen4-35B-A3B engine for sm_86+; BUSL-1.1: ideas only, no code)
- [x] **GDN decode tail** (patch 0042: +1.0 % plain, +0.3 % MTP): the prologue (q/k norm, gates, beta) and conv+state are already fused upstream (fresh kprof:
      ssm_conv_state, gdn<prologue>, rms_norm+mul, unary_gated per layer). Left: fold rms_norm + sigmoid(z) gate into
      the GDN kernel (per-head counter, last block normalizes). -60 kernels/token, ~+1-1.5 %.
- [x] **Sketch lm_head for the MTP draft** (patch 0041, +2 %) (exact variant ruled out, RESULTS): 1-bit sign sketch of the mean-centred
      lm_head rows (31 MB per card instead of 208 MB q6_K), top-16..64 rows by sketch score, exact q6_K rescore of
      those. Draft argmax was inside the sketch top-16 for 48/48 real inputs; a miss only costs acceptance. popc is
      native on sm_35. ~-1 ms per MTP round per card, ~+2-3 %. Replaces the KG_MTP_VOCAB idea.
- Next, from RESEARCH.md section 4 (measurements with existing tools first): verify-pass expert union (A),
  SER threshold KLD (B), pp512 kernel profile (D), two-turn server prefix-cache check (E), opthr LOP variant (J).
- [x] **Max context** (tensor 50/50 + MTP, f16 KV, RESULTS): 48k is the limit (56k loads but OOMs in a long prefill,
      64k fails at the first request). Open: -ctk/-ctv q8_0 for more (check FA on Kepler and tg cost).
- [-] **Verify-pass expert dedup** (negative, -3 %: x traffic of the 2-column body, RESULTS) (RESEARCH A; measured: 2 tokens use 11.7-13.0 unique experts of 16, RESULTS):
      MoE GEMV channel per unique expert with a per-token column mask, x of both tokens in registers. Gate: microbench
      on real id traces vs the current per-(token, slot) channels; est. +1.5-2.5 % MTP, helps n-max 2 more.
- [x] MoE tail before the AR: moe_weighted_reduction + shexp gate + add in one kernel (seppia folds this plus the
      post-AR part into hc_post_combine). -40 kernels/token, +1-2 %. Done: patch 0045, tg +0.8 %, MTP +0.4 %.
- [ ] PLE rows gathered in-kernel from mapped pinned host memory (UVA) instead of the CPU get_rows split.
      Measure the cost of the CPU split first.
- Wide-draft speculative (DFlash2 / ngram-mod; no DSpark exists for Qwen4) is blocked by the verify cost on Kepler
  (4 tokens = 2x one). Measured: ngram-mod hybrid a loss; DFlash2 45 % acceptance at n-max 2 on this abliterated
  target, ~1.91 tokens per round vs MTP 1.74, tensor mode asserts (RESULTS). Revisit after a 3-token pass <= ~33 ms;
  the tensor-mode target-feature assert is the first fix then. Keep it on the list (owner wants it tried). A slot-powered draft card (P4 / T4 / GTX 1650 class, driver
  470 = Ampere at most; GTX 1060 3GB on hand for a test) only makes sense after that.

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
- [ ] Experts: lossless repack of q4_K / iq4_xs into a layout with fewer integer ops per weight (same size: VRAM has
      no room for larger experts). ~+1-3 %; earlier kernel-level attempts gave nothing (RESULTS: moe4k V3-V6).

## Stage 4 - approach change: kernels below CUDA C
- [ ] **Dependency map first** (before any fusion): dump one layer's graph per device - op, shapes, split vs mirrored,
      AR points, what could stay in registers / shared memory - and mark the fusion islands. ~81 segments per token
      are cut by the AllReduces; the natural island is AR + hc_post + rms_norm + hc_pre (the AR kernel already spins on
      host flags in-kernel, so this is partial cross-layer fusion without a whole-model persistent kernel).
      Target set from the map, not a fixed "2-3 kernels per layer"; ballpark 1255 -> 500-700 kernels per token.
- [ ] **Main architectural lever.** Hand-fused layer glue: everything between two big GEMVs (hc_post + rms_norm + hc_pre + router + top-k +
      shexp gate) in as few kernels as possible; 1255 kernels/token x ~2.2 us + mirrored small ops ~5 ms are the target.
- [~] (2026-12-16: KeplerAs fixed + ctrl-only patcher in bench/sass; ctrl bits give +25 % on synthetic int/FFMA loops, +-3 % per real GEMV, 0 end-to-end; hand rewrite not started) SASS for the hottest kernels (MoE GEMV q4_K + iq4_xs, maybe q8r): the remaining ~35 % issue loss is ptxas
      scheduling / dual-issue / register banks / control words, not reachable from CUDA C or inline PTX.
      Start by reading the SASS of the current q4_K / iq4_xs GEMV (dependency chains, dual-issue pairs, bank
      conflicts) before writing any. Tool: KeplerAs (Zhang et al., PPoPP 2017, GK110 / sm_35 SGEMM near peak). First: check it builds and
      round-trips our cubins on sm_35 AND sm_37 (K40c), else this stage is dead. Expected +2-4 %, weeks of work.

## Ruled out (details in RESULTS.md)
- K80 as a 3rd/4th tensor-split device: down_exps K=512 = 2 q4 blocks (no 4-way split), 770 W on cards vs 700 W PSU,
  no fast slot. Better used for auxiliary models elsewhere.
- Experts in 8 bit (no VRAM, no gain); fewer active experts (quality); F16/BF16 AllReduce wire (accuracy).
