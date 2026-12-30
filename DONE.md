# Done / closed (llama-kepler)

Closed items moved out of PLAN.md (open work stays there). Numbers and negatives in detail: RESULTS.md.

## Closed queue items (numbers as in PLAN.md)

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
24. [x] (2026-12-18, **REFUTED / CLOSED** — tested `KG_GDN_SPLIT=0.4375` [`7/9` heads across all 30 GDN layers, MoE/QSA
       `50/50`, plus `PARTIAL=true` `q8r_t2` for `ssm_out` `nb=56/72`, all `STACK:0`, byte-identical MD5 on `p2`] vs `50/50`:
       `tg128` `48.77 -> 47.78` (`-2.03 %`), `pp4` `98.22 -> 94.60` (`-3.69 %`), CLI MTP `p2` `61.29 -> 60.01` (`-2.09 %`),
       `llama-server` MTP `61.95 -> 59.46` (`-4.0 %`), plain `51.99 -> 49.73` (`-4.3 %`). Adding `KG_AR_FMT=1` on `7/9`
       recovered `+1.2..2.1 t/s` [`tg128 48.37`, `p2 60.84`, server MTP `61.52`] — proving `7/9` shifted the critical path
       onto K40c [PCIe x4], because after `0057`+`0064`+`0066` K40m and K40c are already within ~1 % on `q8r`! Reverted.)
       **Asymmetric Tensor Split for GDN / dense only (`7/9` GDN heads = 43.75/56.25 %, MoE stays 50/50)**.
26. [x] (0065: **DONE**, default ON, `KG_MOE_TAIL_EPI=0` disables — folded 257th `shexp_gate` row into
       `kepler_router_f16_topk8_kernel` epilogue [0 extra CTAs, `REG:46-48 STACK:0`] + fixed `0047`'s MTP regression by
       coalescing `kepler_gemv_q8r_narrow_t2`'s expert-sum epilogue via 128-512 B smem [all 32 warp lanes coalesced,
       `STACK:0 LOCAL:0`]. Flipped `p2` MTP from `-2.34 %` [58.55 uncoalesced] to **`+1.02 %` (`59.95 -> 60.56 t/s`,
       byte-identical MD5 `cd46cead...`)**; `llama-bench tg128` `47.54 ->` **`48.03 t/s` (+1.03 %)**; `llama-server`
       plain `50.78 ->` **`51.11 t/s` (+0.65 %)**; `llama-server` MTP p2 `59.83 ->` **`60.13`**, p3 peak **`63.05 t/s`**
       [-0.52 ms/step]. Open follow-up: Split-Router [128/128 rows hidden behind `shexp_gate_up`].)
       **Fold 257th `shexp` gate row into `0061` fused F16 router + unblock `0047` MoE-tail epilogue for MTP**.

## Stage 1 - hardware, done

- [x] K40c moved from the PCH x4 to CPU 00:06.0 x4 (2026-12-16, +4.4 % tg, +3 % MTP).

## Stage 3 - formats, closed

- [x] (2026-12-18, **REFUTED / CLOSED by KLD gate** — in-place `q8r` simulation of symmetric 6-bit `[-31..31]` & 5-bit
      `[-15..15]` failed `KLD < 0.005` on EVERY subset & group size vs `0065` `q8_0` baseline `PPL 1.6109`:
      `hc_*` 6b/32 `KLD 0.0261`, `hc_*` 6b/128 `0.0236`, `hc_*` 6b/row `0.0326`, `hc_*` 5b/32 `0.0609`;
      trunk-only 6b/128 `0.0287` (`95.2 %` top-1); all-dense 6b/32 `0.0336`, 6b/128 `0.0305`, 6b/row `0.0926` (`92.9 %`).
      Qwen4 dense trunk & `hc_*` MUST stay 8-bit (`q8r` or `dense_i8` per-row f32 scale, item 17); focus shifts to Stage 4 lossless fusion + SAM!)
      Dense `q8_0 ->` linear 6-bit (`q6r_opt`).

## Patch log (details in RESULTS.md)
- 2026-12-30: **0160** (`q4_0_b64` tensor type and kernels for C2): full test 17/17 with the new weights, not deployed, waits for the owner (RESULTS).
- 2026-12-30: **0159** (`kepler-kvtier.cu`, `top-k.cu`) fix of 0152: two cells could be copied into the same row of the KV table after a prompt, silent wrong K/V; repeats of a long prompt now give the same text (12/12, before 0/12). Speed unchanged, full test 17/17.
- 2026-12-30: **0158** (`ggml-backend-meta.cpp`) fix dangling `t_ij->src[s]` / `t_ij->view_src` pointers when a surviving cached graph (`decode_cache`, `0157`) rebuilds after `stc_compute` LRU eviction (`N_STC_SLOTS = 16`, triggered by `> 16` prefill graphs in `cancel.py` on a 30k prompt): re-initializes evicted views bottom-up (`view_src` & `src` before consumer) into the clean next compute slot and relinks `src`/`view_src` on surviving compute tensors (`506` stale pointers relinked in `cancel.py`, fixing `cancel.py` `texts part at char 26` -> `texts equal`, `127/152` drafts, `run(False)` `78.0 -> 84.4 t/s`). **0001-0158 deployed to production**: `BIG=2 NMAX=2 CTV=q4_0 SLOT_MIB=250 MMTIER=1 bench/fulltest.sh` **17/17 PASS** in `31m24s` (`pp4096 469.32`, **`decode 82.41 t/s`** vs `77.28` in `0151` **`+5.13 t/s` / `+6.64 %`**, `turn 271 ms` vs `294 ms`, 380k `374 t/s` -> `64.7 t/s`, `cancel 1/1`, `ckpt 1/1`, `40/40` varied, edits `106.40`, `30/30` images, `0` errors, `12074 MiB`, `76 C`; live `:8080` `512x384` `1.84 s` prompt / `2.80 s` wall, `11933/11839 MiB`, `9153 MiB` RAM avail).
- 2026-12-30: **0157** (A55) keep per-`n_tokens` `decode_cache` across prefill ubatches (`llama-context.cpp`, `KG_DCACHE_KEEP=1` default ON, `0` disables; paired with `0158` meta relink fix for `> 16` prefill ubatches): alternating A/B (16/16 + 3/3 repeated SAM edit hashes **100 % bit-exact**!) `head_test` `78.99/79.27 ->` **`81.49/81.54 t/s` (`+2.39 t/s` / `+3.02 %`, `25.45 -> 24.7 ms/r`)**, 10x64-tok short requests / tool calls `78.57/80.41 ->` **`89.21/89.34 t/s` (`+9.79 t/s` / `+12.3 %`, `-114 ms/req`)**.
- 2026-12-30: **0156** (A54) chunk short deep-chat turns (`n = 5..64`, `K->ne[1] >= 8192`, `KG_KT_CHUNK_MAX=64`, `0` disables) in 4-query slices through `kepler-kvtier` hot table without `kt_forget` (`0 MiB` VRAM, 0 new kernels): eliminates full-layer PCIe copy (~1.6 GB at 400k) and hot-table wipe on user messages & tool calls; at 92k `-58..-72 ms` prompt + `+7.4 t/s` warm decode (`-167 ms` wall); at 405k `-208..-324 ms` prompt (`-25..-35 %`) + `+3.4..+6.5 t/s` warm decode (`steady 68.57 t/s`, `-458 ms` wall).
- 2026-12-30: **0155** (A52) 8B `uint2 {col, val}`, local VRAM mirror (`80 KiB`) for own half, and fused `k_qsa_sync` inside `k_qsa_merge` (`top-k.cu`, all kernels `STACK:0 LOCAL:0`, 6x fewer PCIe read txns, `-10` launches/round): standalone 2-GPU `bench_a52_2gpu` `16.60 -> 8.92 us/layer` (`T=2`), `18.85 -> 9.52 us/layer` (`T=3`, `1.98x`); 405k steady decode `66.34` (`65.15/67.53`) -> **`67.98 t/s`** (`68.57` with `0156`).
- 2026-12-30: **0154** (A51) vectorized persistent `PRMT` `Q6_K` rescore (`kgs2_rescore_st<4,3>`, 8-byte smem banks, `REG:159 STACK:0 LOCAL:0`) for both target (`1920` cands) & draft (`240` cands) `lm_head` sketches (`KG_TSK_FAST=1`, `0 MiB` extra VRAM, 100 % bit-exact 18/18 hashes, + opt-in `KG_TSK_GLOB`): standalone `bench_a51` `4.8–6.1x` faster (`-240 us` `NC=2`, `-359 us` `NC=3` on K40m); alternating A/B vs `0153`: `head_test` `78.27/78.48 ->` **`79.19 t/s` (`+0.81 t/s`, 6/6 faster)**, `T=0` 12p `84.67/84.64 ->` **`85.39 t/s`** (`fast_512` `85.57`), `T=0.7` 6p `79.42/78.97 ->` **`79.76 t/s`**. Cumulative `0151 -> 0154`: `head_test +1.81 t/s (+2.34 %)`, `T=0 +2.73..+2.91 t/s (+3.3-3.5 %)`, `T=0.7 +2.03 t/s (+2.61 %)`, all 100 % lossless.
- 2026-12-30: **0153** (A48) post-draft2 abort-to-T2 gate (`common/speculative.cpp`, `KG_MTP_EVICT_P2=0.55`, `KG_MTP_ADAPT=0.60`, `KG_MTP_ADAPT_DOWN=0.50`, pre-accept check so evicted drafts never touch the sampler; 100 % lossless, 6/6 deterministic across runs): exploits the `1.7 ms` draft2 vs `5.0 ms` T=3 verify asymmetry. Alternating A/B on `0152` vs `0151`: `head_test` `77.38/77.37 ->` **`78.27/78.25 t/s` (`+0.88 t/s` / `+1.14 %`, acc `74.5 %` vs `72.6 %`)**, `T=0` 12-prompt `82.69/82.63 ->` **`84.25 t/s` (`+1.59 t/s` / `+1.92 %`)**, `T=0.7` 6-prompt `77.69/77.78 ->` **`78.59 t/s` (`+0.86 t/s` / `+1.10 %`)**.
- 2026-12-30: **0152** (A50) Kepler KV-tier micro-optimizations (`kepler-kvtier.cu`, all 15 kernels `STACK:0 LOCAL:0`, `0 MiB` extra VRAM, 100 % bit-exact SHA-256/MD5): decode write-allocate (`kt_store_wa`, `n <= 4`, `KG_KT_WA=1` removes 20–30 guaranteed PCIe misses & 10 `kt_void` launches/round), parallel K+V warp load in `kt_fill<144>` (`17+9=26<=32` lanes, `KG_KT_PARV=1`, drops regs `37 -> 32`), `__umulhi` reciprocal replacing runtime `% n_set`, and 2-bit saturating freq + attention-sink (`0..63`) protection in top 2 bits of `use[]` (`KG_KT_FREQ=1`): alternating A/B vs `0151` (`11838 MiB` both) `head_test` `77.38/77.37 ->` **`77.73 t/s` (`+0.35 t/s`, 6/6 faster)**, `T=0` 12-prompt `82.69/82.63 ->` **`82.85 t/s`**, `T=0.7` 6-prompt `77.69/77.78 ->` **`78.04 t/s` (`+0.30 t/s`, 6/6 faster)**.
- 2026-12-29: **0151** (A45) GPU-streamed `mmproj-F16.gguf` (`857.6 MiB`) in pinned host RAM + `120.1 MiB` compute buffer aliased into `kepler-kvtier`'s VRAM table (`KG_MMPROJ_TIER=1`, `KG_KV_SLOT_MIB=250`, native Kepler `fattn-tile` on ViT `head_dim=72`, top `48 MiB` weight staging, cuBLAS handle teardown on `graph_end`): **100 % lossless `5.1-6.4x` faster `512x384` images** (`12.2 s -> 1.9-2.4 s`), **`9-10x` faster `1600x1200` (996 tok) images** (`69.8 s -> 6.9-8.0 s`, ViT alone `~12-14x`), `imgloop.py` 30 images `~320 s -> 58-63 s` (`30/30 ok`), `0 MiB` extra startup VRAM (`11559/11559 MiB`), `62,144` hot KV slots/layer (`+9.1 %` vs `0149`). **0001-0151 deployed**: `BIG=2 NMAX=2 CTV=q4_0 SLOT_MIB=250 MMTIER=1 bench/fulltest.sh` passed **17/17** in `31m46s` (`4m18s` faster than `0150`: `pp4096 469.68`, `decode 77.28`, 380k `376 t/s` -> `64.9 t/s`, edits `106.02`, `30/30` images, `0` errors, peak VRAM `12069 MiB`, `76 C`).
- 2026-12-29: **0150** mixed KV cache `K=q8_0, V=q4_0` for Kepler QSA (`kepler-qsa.cu` branchless single-pointer `kq_load_ptr` + exact `0x4B000000` `kq_decode_q4_0`, `kepler_qsa_dec<true>` `REG:126 STACK:0`) and host KV tier (`kepler-kvtier.cu` `row_k=272, row_v=144`, `9 uint4`s; `-ctv q8_0` remains 100 % bit-identical to `0149`): **`-1.0 GiB` pinned host RAM** (`4250 -> 3250 MiB`), **`+31.2 %` hot VRAM slots/layer** (`56,952 -> 74,748` at `slot=300 MiB`), `-23.5 %` disk chat cache size, 40-prompt `draftlog` **`85.79` vs `85.56 t/s`**, 380k 3-depth needles 3/3 (Colab L4 32k+98k QA **95/96**, 0 regressions; keep KV Hadamard rotation ON). **0001-0150 deployed with `-ctv q4_0`**: `BIG=2 NMAX=2 CTV=q4_0 bench/fulltest.sh` passed 17/17 (`pp4096 476.39`, `decode 77.96`, 380k prompt `381 t/s` -> `65.7 t/s`, edits `107.26`, 30/30 images, 40/40 varied, 0 errors, `11978 MiB`, `76 C`). Closed same day: upstream `#36036` `dsv4_hc_pre_vec` (`float4`, neutral), PCIe `MaxReadReq=4096` (0.00 t/s delta).
- 2026-12-29: **0148** merged CUDA graphs with short `[0,1)` prologue (`KG_GRAPH_MERGE=8`, `KG_GRAPH_FIRST=1`), exact `total_weight`, small-first LRU eviction (8.8x fewer evictions), and capture-both-before-launch: `head_test` `79.00 -> 79.54 t/s` (`+0.68 %`), `draftlog` 10-text mean `85.15 -> 85.96 t/s` (`+0.95 %`, 10/10 faster/tied), `-1 MiB` VRAM, 100 % bit-exact. **0149** 45/55 sharded QSA decode indexer (`KG_QSA_SHARD=45`), dedicated 80-reg `T=3` kernel (`KG_QSA_T3=1`), and 3-stage multi-block `float4` top-k (`KG_TOPK_MB=1`) + 4 KB/tok pinned-RAM merge (guarded by `ggml_cuda_has_2gpu_ar()`, all `STACK:0 LOCAL:0`): 386k steady `60.82 -> 65.28 t/s` (`+7.3 %`, `-1.98 ms/round`), 100k `74.10 -> 74.54 t/s`, 100 % bit-exact. **0001-0149 deployed**: `BIG=2 NMAX=2 bench/fulltest.sh` passed 17/17 (`pp4096 474.26`, `decode 79.42`, 380k prompt `379 t/s` -> **`66.3 t/s`** decode after it, needle ok, 30/30 images, 40/40 varied, 0 errors, `11978 MiB`, `76 C`).
- 2026-12-23: slot save / restore tested across a restart: 98k tokens back in 4 s instead of ~7 minutes. No code needed.
- 2026-12-24: **0108** q8 matrix groups with addresses in registers, **0109** hyper-connection site with less work before its first barrier: 23.9 -> 23.5 ms per round, 73.1 -> 74.4 t/s.
- 2026-12-24: **0110** half of the iq4_xs weights through I2F (neutral), **0111** server abort on a repeated prompt, **0112** hyper-connection site for 3 and 4 tokens, **0113** n_kv in steps of 1024 for decode: 74.7 -> 77.3 t/s, **0114** wait for short catch-up decodes of the draft head (possible hang, never seen).
- 2026-12-24: **0115** router + top-8 in the site kernel, 12 more sites fused: 77.4 -> 78.0 t/s. A6 (draft gate) and A7 (early staging) closed, negative.
- 2026-12-24: **0116** a chat turn keeps the checkpoint it was restored from (-0.09 s per turn), **0117** fewer catch-ups of the head during suffix drafts (+7..8 % on code edits). A18 (checkpoint before `<think>`) not needed.
- 2026-12-24: **0118** cell lists for prompts from 4096 cells on (pp8192 +6.3 %), **0119** delta net kernels for prompts (+4.5 %). A16 closed without code.
- 2026-12-25: **0120** n-gram rows read ahead (+1 % on new text), **0121** grouped expert GEMM (prompts +7..9 %, 128-256 tokens +11..29 %), **0122** sparse prompt attention loads ahead (+3 % from 4096 cells on).
- 2026-12-25: **0123** decode kernel for the sparse attention (+3 % after 5k tokens, +1.4 % after 24k), **0124** cheaper top-k (+1.2 % after 24k).
- 2026-12-25: **0125** expert tiles with 3 columns per thread, grouped by shape (server prompts +1.1 %), **0126** draft head without attention and experts on prompt tokens (+0.4 %; draft ubatch 256 another +1 %).
- 2026-12-25: **0127** draft head only stores K/V on prompt tokens (0.3 s less per prompt, 5k prompts 420-428 t/s); full production test passed.
- 2026-12-25: **0128** last block of the target skipped where the draft head reads nothing (24k-50k prompts +2..3 %).
- 2026-12-25: **0129** hyper-connections of a prompt split over the cards by tokens (+3 %, 98k prompt 453 t/s).
- 2026-12-25: **0130** lm_head sketch with 64 candidates as documented (A23), joint KLD again (A24), wait for the target before deferred draft rows (A25), n_kv steps of 4096.
- 2026-12-26: **0137** second draft token with the tuned head A1 where the head is sure, **0138** the indexer needs no mask and no table of pool cells (+1.6 % in decode at 96k),
  **0139** 200 captured graphs per card (+2.1 % with up to two drafts). 0137 passed the full test. For 0131-0136 see `patches/` and RESULTS.
- 2026-12-24: **0107** expert kernels with x in registers and a shorter decode: 24.8 -> 24.0 ms per round, 70.9 -> 72.6 t/s. **0106** sync for draft decodes that nobody reads.
- 2026-12-24: **0105** one launch per hyper-connection site (AllReduce + hc_post + norm + hc_down + hc_up + hc_pre), 2-token batches: 70.1 -> 70.8 t/s, identical texts.
  Negative the same night: hc chain split between the cards, MTP head A1 (RESULTS).
- 2026-12-24: **0104** NaN survives the int16 wire. **0001-0104 deployed**: 98k prompt 276 s, then 64.4 t/s; 70.3 t/s on the 6 prompts.
- 2026-12-23: **0103** conv window read in place for prompt batches: prefill 392 -> 398 t/s (+1.5 %), bit-identical.
- 2026-12-23: **0102** indexer keys read once per round, top-k through a sampled bound: 98k context 58.7 -> 64.9 t/s (+10.6 %), prefill at 64k +1.7 %.
- 2026-12-23: **0101** hc_post of prompt batches without divisions: prefill 356 -> 370 t/s (+4.0 %), bit-identical.
- 2026-12-23: **0100** narrow SGEMMs split along K: prefill 351 -> 357 t/s (+1.6 %), KLD below the noise floor.
- 2026-12-23: **0099** cuBLAS SGEMMs with the weight transposed: prefill 333 -> 353 t/s (+6.0 %), +5.0 % at 32k depth, KLD 0.000000.
- 2026-12-23: **0095** the draft head only gets the start and the end of a long prompt: 24k prompts -6.6 % time, same generation speed.
- 2026-12-23: **0096** candidate prefilter with grammars: +7.6 % for every request with tools, same texts. **0097** suffix drafts up to 131072 tokens back:
  +16 % when copying from the start of a 45k prompt. **0098** draft length by expected acceptance (only with n-max > 1).
- 2026-12-23: **0094** indexer scores of prompt batches in registers: 304 -> 310 t/s at 32k depth (+1.9 %), KLD below the noise floor.
- 2026-12-23: **0093** sparse prefill attention with register tiles: 299 -> 313 t/s at 16k depth (+4.7 %), KLD below the noise floor.
- 2026-12-23: **0092** AllReduce of prompt batches in block-scaled int16: pp4096 317 -> 335 t/s (+5.4 %), KLD at the noise floor. int8 (+9.9 %) rejected on quality.
- 2026-12-23: **0091** AllReduce copy path in both directions at once: prefill +5 % (`-ub 1024` pp4096 302 -> 317 t/s), identical.
- 2026-12-23: PLE host gather: neutral, reverted. chonk.cpp and ds4-recipe read.
- 2026-12-23: **0090** grouped expert GEMM: narrow tiles use all warps, pp512 256 -> 276 t/s, bit-identical.
- 2026-12-23: **`-ub 1024 --spec-draft-n-ubatch 128` at 100k**: 98k prompt 500 -> 421 s, stress test passed, 74 MiB left.
- 2026-12-23: **0089** GDN kernel without the unaligned path: 68.96 -> 69.55 t/s, bit-identical.
- 2026-12-23: other AllReduce + hc_post kernels: none is faster than the production one, closed.
- 2026-12-23: **0088** attention over cell lists, no mask over the cache: 8.2 -> 6.4 MiB per 1k tokens, **`-c 102400` passes the full test** (98k-token prompt), decode at 38k depth 60.9 -> 62.4 t/s, bit-identical.
- 2026-12-23: **0083-0087** context 56k -> **88k** (`-c 90112`, K/V q8_0, 86k-token prompt + image + 40 requests ok) and **prefill of long prompts 156 -> 208 t/s**:
  0083 K/V cache q8_0 (KLD against BF16 unchanged, -1.2 % speed), 0084 one F16 copy of the MoE router (-82 MiB), 0085 top-k above 44.8k cells in one
  launch, 0086 sparse attention in the prefill, 0087 no partial attention results.
- 2026-12-23: **0082** compact indexer cache: 5.5 -> ~0.7 MiB per 1k tokens and card, 54k-token prompt ok at `-c 57344`, same speed, bit-identical with `KG_HC_FUSE=0`.
- 2026-12-22: **0081** launch settings tuned for cold instruction caches (code is fetched from DRAM at every launch in the graph): server MTP n-max 1 67.7 -> **70.3 t/s**, 25.9 -> **25.0 ms per round**, n-max 2 62.9 -> 64.6. KLD at the noise floor.
- 2026-12-22: **0078-0080** latency inside three small kernels (hc_up + HC_PRE, router + top-8, shexp down + MoE tail): 26.6 -> **25.9 ms per round**, server MTP n-max 1 **67.65 t/s** (6 prompts), 0078 + 0079 on Q4_K experts 66.8 -> 68.0 (24 prompts). KLD at the noise floor.
- 2026-12-22: **0077** the GDN replay reads its pending rows in place, 90 launches per round and card less: server MTP 65.7 -> **66.7 t/s (+1.5 %)**, same output.
- 2026-12-22: **0076** limit of 120 captured CUDA graphs per card (`KG_GRAPH_MAX_INST`): VRAM after varied requests ~12.1 -> 11.9 GB at 32k context, -0.2 % speed.
- 2026-12-22: **0075** twice the blocks per SMX on the K40c for the persistent dense kernels: pp3 / pp4 +2 %, MTP n-max 2 64.4 -> 65.1, n-max 1 unchanged. Closed: dense_i8 (quality), q8r scale table, texture fetch.
- 2026-12-22: **0074** `llama-perplexity` `KG_KLD_TOPK=k`: total variation distance after top-k (what a sampler sees).
- 2026-12-22: **0073** q8r path for the MTP eh_proj with 3-4 tokens (`KG_EH_WIDE=1` default ON): server MTP 64.9 -> **66.2 t/s (+2 %)**.
- 2026-12-22: **0072** fixed the candidate choice of the 0062 target sketch: KLD 0.093 -> 0.018, same top-1 99.23 -> 100 %, top-k 40 TV 0.0176 -> 0.0009, -0.3 % tg128. Also closed: FP16 AllReduce wire (+0.3 %, KLD 0.0045).
- 2026-12-22: chain-tuned MTP heads v3/v5 tested: no gain now (n-max 1 64.7/64.6 vs stock 64.9; best n-max 2 63.5). Worth a retest when a 2nd draft costs < 6.9 ms.
- 2026-12-21: **0071** read barrier in the fused AllReduce + hc_post + norm kernel (`KG_HC_BARRIER=1` default ON): fixes a race with 2-4 token batches that randomly shifted logprobs on short prompts (not seen with MTP). 25 of 1800 deviating requests -> 0 of 1800, no speed cost. Also closed: q8r_exact WIP, negative (-0.4..-0.9 %), not merged.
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

## Ruled out (details in RESULTS.md)
- K80 as a 3rd/4th tensor-split device: down_exps K=512 = 2 q4 blocks (no 4-way split), 770 W on cards vs 700 W PSU,
  no fast slot. Better used for auxiliary models elsewhere.
- GK110 Dynamic Parallelism: child launch from GPU costs ~5-15 us (up to 95 us) vs ~1.7-2.9 us per CUDA Graph node.
- Experts in 8 bit (no VRAM, no gain); fewer active experts (quality); F16/BF16 AllReduce wire (accuracy).
- The stock unsloth quant as the serving model (tg 27.5 vs 44.5: its IQ4_XS experts miss our kernels; acceptance same).
