> **History, not maintained (closed 2026-12-26, state 0136).** The open work is in PLAN.md. "PLAN item N", "queue N", "stage N" and rows A1-A33 in other files mean the texts below.
> Estimates here are from the time of writing and were mostly not confirmed; the results are in RESULTS.md.

# Plan: everything the two K40s can give for Qwen4-35B-A3B

Single-model project: anything that only helps this model is in scope (custom formats, hand-fused kernels, SASS).
Targets: 50 t/s first (owner, 2026-12-16; reached with MTP), then as far as the hardware goes. Numbers and negatives:
RESULTS.md; closed items and the patch log: DONE.md; unverified ideas: TOTEST.md. Work through the queue without asking between items (owner); push after each finished item.

## Status (2026-12-25, patches up to 0136; production runs 0109, 0136 passed the full test and waits for the deployment)
- **0110-0113: server MTP 77.2 t/s**, 22.7 ms per round; fix of a server abort on a repeated prompt (0111). 0114 closes a possible hang of 0112 after images. **0115: 78.0 t/s**, 22.5 ms per round. 0117: edits and copies of code 105-112 t/s (before: 98-104).
- **0136 passed the full production test** (`bench/fulltest.sh`); short chat turns take half the time (15 new tokens 0.63 -> 0.28 s). 0130 did, too, with `--spec-draft-n-ubatch 256`: 77.3 t/s, 98k prompt 217 s (452 t/s), 73.2 t/s after it; the deployment is the owner's decision.
- **Order of the open work (2026-12-25, after the repo review):** A23, A24, A25 done (0130) -> deployment (owner) -> A26 -> A27, A28, A29 done -> the rest. A26-A33 come from reading, none is measured. 0129 is done: +3 % on prompts.
- A1-A8, A10, A11, A18-A20 and A22 are done or closed. Left in part A: A5 (needs a better head), A9 and A12-A14 (change the quality: owner's word), A15 (only for more than 128k), the sparsity half of A17 (quality), A21 (no gain, robustness).
- **0105-0109: server MTP 74.4 t/s**, 23.5 ms per round (6 prompts), 68.9 t/s after a 98k prompt, prompts 355 t/s at 98k. The rig is on again since 2026-12-24 10:39 CET for the list below; production is stopped while tests run.

### What is open (2026-12-24, after the second research report; this list goes before the older item texts below)
Every open row of TOTEST.md has a row here; the check and the source of an idea stand there, results in RESULTS. "est." = not measured.

**A. No owner decision needed, in this order**
| # | item | state |
|---|---|---|
| A1 | limit of captured graphs against two drafts (0076, 0098) | **closed, negative** (ab164-ab170): merging the graphs saves ~6 MiB per width and no time; captures only for the usual widths: n-max 2 73.7 against 74.6 t/s for n-max 1. Only 6 % of the rounds have a 3-token pass |
| A2 | mix of PRMT and I2F in q8r, iq4_xs, q4_K, q5_K | **done, 0110**: iq4_xs GLU -11 % in the bench, a tie end to end (ab163); q4_K, q5_K slower |
| A3 | cubic instead of the codebook lookup for iq4_xs (half / all weights) | **closed**: no gain in the bench |
| A4 | `kepler_hc_site_q8r` for 3 tokens (today 2 only: `ne[1] != 2`) | **done, 0112** (3 and 4 tokens): 30.9 -> 30.4 ms per 3-token round, +1.5 % with always two drafts. n-max 2 is still behind n-max 1 (75.5 against 77.3 t/s with 0113) |
| A5 | expert dedup for 3 tokens on top of 0107 | low now: 3-token passes in ~6 % of the rounds; only after a better head (B, `K_train` = 1) |
| A6 | no draft at all after a very unsure token (p1 < ~0.22-0.36) | **closed**: simulated on 5855 logged rounds: at most +0.15 % (ab181); the target's own confidence is no usable signal before the head |
| A7 | producer kernels (wo, ssm_out, shexp down) write the AllReduce partial to host memory themselves | **closed, negative**: -1.6 us per exchange in the bench, -0.6 % in the model (ab183) |
| A8 | router + top-8 at the end of the site kernel (40 MoE sites) | **done, 0115: +0.9 %** (77.4 -> 78.0 t/s), with 12 more sites fused |
| A9 | V cache smaller than K (V = q5_0, or q4_0 + FWHT); skip V cells with weight < 1e-6 | KLD + dNLL + 98k needle; est. -0.1..-0.2 ms at 95k, ~121-125k context |
| A10 | cuBLAS algorithm sweep (`cublasGemmEx`), 2048 x 2048 is 19 % slower on the K40c | **closed**: `cublasGemmEx` does not run on Kepler (status 8) |
| A11 | write-combined host memory for the exchange | **closed**: no difference in the bench |
| A12 | gate/up iq4_xs from BF16 in a sign + 3-bit codebook, or FWHT-256 + Q4_1 | KLD + dNLL of one converted group first, no kernel; est. -0.35..-0.6 ms per round, no extra VRAM |
| A13 | one cell list for both verify tokens (item 25, Q9-1) | low: high quality risk, est. -0.5 ms at 95k, ~0.1 ms short |
| A14 | GDN state in FP16 with stochastic rounding (item 25) | low; est. -0.25 ms per token, quality risk |
| A15 | K/V tiering for more than 128k context | **owner approved 256k, then 400k (2026-12-25)**; TOTEST Phase 2. Step 2a done (2026-12-26): the attention looks everywhere, but the old cells repeat; ~0.2-0.4 ms per round at 256k with a cache (calculated). Next: 2b, design in TOTEST Phase 2 |
| A16 | acceptance calibrator / entropy gate, block verification for temperature > 0 (item 23) | **closed**: within the noise at temperature 0.7 (ab121); one draft token leaves block verification nothing to win |
| A17 | chunked WY delta net for prompts; LaRoSA / TEAL activation sparsity (item 25) | delta net **done, 0119** (exact, other data layout instead of WY): +4.5 % on prompts. LaRoSA / TEAL open: changes the quality, the owner decides |
| A18 | checkpoint right before the trailing `<think>` of the prompt, kept when the one at the prompt end is made (TOTEST) | **closed, not needed**: turn 2 already reuses all but 4 tokens. Found on the way: **0116**, -0.09 s per turn |
| A19 | guards for the SAM drafter: ring of rejected suffixes, cooldown, larger minimum at long context, gate against a confident MTP head (TOTEST) | **done, 0117**: the guards give +2.5 % on JSON and nothing elsewhere; more rows put off by the head: **+7..8 % on edits and copies** |
| A20 | rebuilt graphs at every step of n_kv | **done, 0113: 74.7 -> 77.3 t/s**. Left: ~60 ms per rebuild (build, one direct run, capture), once per 1024 tokens, and once per width at the start of a request |
| A21 | `kepler_gemv_q8r_t2_multi` (0108) keeps a `for (bool more = true; more;)` loop, the form that nvcc 11.8 compiled wrongly in 0109 | low; the current build is bit-identical, a counted loop would not depend on the next build |
| A22 | suffix drafts of up to 7 tokens while the cursor stays locked on (copies): ~6.5 ms per further token, so ~7.4 instead of 8.3 ms per token | **closed, negative**: 114.7 -> 88-93 t/s, the narrow kernels end at 4 tokens (ab192) |
| A26 | exact lm_head for requests with `top_k <= 0` or logprobs | **done, 0132**: equal to a run without the sketch; other requests unchanged |
| A27 | profile of a 3-token round against a 2-token round | **done**: no slow path, the third token costs 4.4 ms, a round with 2 drafts ~29 ms. A second draft pays only with a better head, `K_train` = 1 is the better goal (RESULTS) |
| A28 | fixed part of a short chat turn (~0.5 s) | **done, 0131: 0.63 -> 0.28 s** for 15 new tokens |
| A29 | task benchmark: code, reasoning, Russian, tool calls, several passages at 32k / 98k | **done**: 275 of 296 with production settings, 279 with exact ones, p = 0.52: no measurable loss; 35 of 36 right at 32k / 98k. Baselines in `bench/tasks-0132-*.json` |
| A30 | DFlash2 again with the upstream fixes, acceptance only, off the rig | TOTEST R7; stop below ~67 % at 2 drafts |
| A31 | single upstream commits: `--cache-disk`, two bug fixes | **done, 0133-0136**: back to an 86k chat in 3 s, after a restart in 5 s, instead of 184 s |
| A32 | one full-test script with pass / fail limits; README quick start; `build.sh` guard | **done** (`bench/fulltest.sh`) |
| A33 | new upstream base for the whole series | TOTEST "Upstream since our base": 36 conflicts in 21 files today. Once, before A15 step 2c |
| - | more layer glue in fewer launches (stage 4) | partly done (0105, 0109); A8 is in 0115 |
| - | hc_post + norm in one kernel for prompts (Q9-3) | **done, neutral** (ab159): 398.0 vs 399.1 t/s, dropped |

**B. Owner's word needed**
| item | state |
|---|---|
| MTP head trained for the first token only (`K_train` = 1; item 26) | **closed on the pilot's numbers** (RESULTS, 2026-12-26): v3, A1 and A2 all end at or below the stock head on the first token; +0.5 points would be +0.3 % |
| VBIOS: core clock 875 -> 1000-1050 MHz, memory stays at 3004 | owner only; the largest single lever, est. +10-15 % |
| Deployment of 0136 | see RESULTS for the full test; it has the fix of A23, no `KG_TSK_T` needed in the unit |
| CI in Jenkins without a GPU: `git am`, compile, spillgate, documented defaults against the code | TOTEST R9; change of the homelab |
| PCIe | **read 2026-12-24:** MaxReadReq 512 on both cards; relaxed ordering and ExtTag already on, ASPM off; MaxPayload 256 (K40m) and 128 (K40c, limit of its root port 00:01.1). Only MaxReadReq 4096 and StreamMemOps are left; est. at most -0.05..-0.15 ms |
| Q4_K down experts in layers 32-39 | -268 MB over both cards (~+20k context, calculated), KLD +0.0016 (`research/2026-12-24-sensitivity-map.md`) |
| gate/up IQ4_XS -> Q4_K | ~-2 % ms per round, +237 MiB per card |

### Older status lines
- **0083-0088: 100k context** with K/V q8_0 (`-c 102400`), long prompts 200-208 t/s, decode 69.0-69.5 t/s (f16: 70.1), 55.4 t/s at 98k depth.
- **0081: server MTP 70.3 t/s**, 25.0 ms per round (6 prompts), 71.0 with Q4_K experts (24 prompts).
- 0073: server MTP 66.2 t/s (6 prompts, `bench/head_test.py`; 64.9 before).
- **Baseline on the Xeon E3-1220 v2** (`bench/hwab.sh`): server MTP **64.65** t/s, server plain **54.87**, CLI MTP 6-prompt
  mean 62.78, tg128 **53.57**, pp512 256. The numbers below are from the Celeron G1610 (2026-12-18).
- Config: `-sm tensor -ts 50/50 -fa 1`, MTP `--spec-type draft-mtp --spec-draft-n-max 1`, env `KG_MTP_SKETCH=1`,
  original MTP head (the unsloth Dec-7 head does not help n-max 1). Both cards CPU Gen3 x8 since 2026-12-23 (before: K40m x16, K40c 00:06.0 x4 Gen2).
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
- Realistic floor with the current structure: ~18 ms/token -> ~55 t/s plain, ~60-63 with MTP n-max 1. (Estimate of 2026-12-18; passed since: 74.4 t/s with MTP.)
  Past that only with the "approach change" stages below (~13-14 ms -> ~70 plain / ~80 MTP).

## Queue (open, in order)
0. [x] **Longer context (owner, 2026-12-23), before more speed work.** 40k is the limit now (12074-12107 of 12206 MiB per card).
       Cost per 1k tokens and card: 16.5 MiB = KV f16 11 (11 QSA layers x 2 heads x 256 x K+V, split over the cards) + indexer cache
       5.5 (mirrored). Checked: 32k -> 40k took 133 MiB at load. All sizes below are calculated, not measured.
   - [x] a. (0082, 2026-12-23: 56k runs, 52 MiB left) **Compact indexer cache, no quality change, ~56k.** `build_qsa_sel` keeps raw key | pooled key (2 x 128 f16) for every token.
         Pooled keys are needed for 1 row in 4 only, raw keys only for the open block and for blocks that get regrouped.
         Store pooled rows by block + a small window of raw keys: 5.5 -> ~0.7 MiB per 1k. Check rollback (MTP rejects),
         context checkpoints, prompt cache save / restore, and the fused kernel of 0069 (`kepler_qsa_kpool_update_f32_f16`).
         Done when: same texts as before at 32k, 38k needle prompt ok.
   - [x] b. (0083, 2026-12-23) **KV q8_0**: KLD against BF16 0.01090 vs 0.01073 with f16, -1.2 % speed.
   - [x] c. (0084) **One F16 copy of the MoE router**, -82 MiB per card.
   - [x] d. (0085, 0086, 0087) top-k above 44.8k in one launch; sparse prefill 156 -> 208 t/s at 38k; **`-c 90112` passes the full test**,
         102400 runs out of memory after the 98k prompt.
   - [x] e. (0088) **Attention over cell lists instead of a mask over the whole cache**: 8.2 -> 6.4 MiB per 1k; **`-c 102400` passes the full test**.
   - What is left per 1k tokens and card: KV q8_0 5.84, indexer cache 0.7, indexer scores + pool mask of a 512-token batch 0.75 at most.
         The rest is in the KV: only a 4-bit cache (quality, item 13) goes further.
   - Last resort, only on the owner's word: smaller experts (quality), K80 (770 W of cards vs 700 W PSU, only the Gen2 x4 slot is free, no Above 4G option in the BIOS,
     cooling, no 4-way split of `ffn_down_exps`, so layer split at a fraction of the speed).
   - Cheapest way past 100k: Q4_K down experts in layers 24-39 free 256 MiB per card = ~+40k context (calculated at 6.4 MiB per 1k, not run); KLD 0.0027 -> 0.0062 (RESULTS).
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
11. [~] (2026-12-24: the hot shapes were tuned by hand per card in 0090, 0107-0109; an autotuner only pays for another model or card) **Shape autotuner**: every real GEMV shape x config per device (sm_35 vs sm_37) at load, cached to a file;
       replaces hand-written row-count heuristics (configs differ up to 2.2x). Fold in:
       - [x] (2026-12-23: GEMV for all batches is 256 -> 207 t/s, closed; 0090 fixed the K40m kernel instead) per-device `mmid` threshold (`kepler_mmid_gemm` is 2.5x slower on K40m than K40c -> GEMV for all batch sizes on K40m);
       - **SMX memory knobs**: 8-byte smem bank mode (`cudaSharedMemBankSizeEightByte`, already +8 % on `q6_K` in 0026)
         and 3 L1/smem splits (`48/16`, `16/48`, `32/32 KB`) for `q8r_t2` and QSA decode;
       - **selective `sm_37` fatbin** ONLY for register-heavy kernels (`q6_K_kq`, `q8r_t2 NC=3..4`, `flash_attn_tile`)
         so K40c (`cc 3.7`) uses its 131K regs / 112 KB smem (already verified neutral on MoE GEMV).
12. [x] **Prefill**: (2026-12-23) `-ub 1024 --spec-draft-n-ubatch 128` at 100k, 98k prompt 500 -> 421 s; 2048 does not fit. 0090 on top.
13. [x] (0083: q8_0, see item 0b) **KV q4_0** stays open only if q8_0 is not enough: needs a FWHT-256 rotation and its own KLD run (basalt:
       +0.0063 vs int8 for a 4-bit format on this model). K is more sensitive than V.
14. [x] (2026-12-23: closed, the CPU split and the disk cost <= ~1 % of prefill, RESULTS) **PLE rows from mapped pinned host memory** (UVA, gathered in-kernel) instead of the CPU get_rows split;
       measure the CPU split first (the disk part is <= ~2 %, RESULTS).
16. [x] **Keep the last chat over a server restart**: closed, the owner does not want it (2026-12-23). It works (RESULTS).
26. [ ] **MTP head tuned on our own target** (owner has Google Colab, 2026-12-23). Code and recipe: github.com/zengjiajun0623/qwen4-mtp-chaintune (v3 / v5 of
       RESULTS): 2.6M generated tokens, 52M trained weights, < 1 h on an RTX 3090. Its author got nothing from tuning step 1 alone, the gain is in drafts
       2-4. So the aim is n-max 2 ahead of n-max 1 (today 3 % behind). v3 step 2 here: 0.45 / 0.77 = ~58 % accepted, the card says 69.5 % (English,
       original model, expected acceptance at T = 1, so not the same measure). Calculated: 69.5 % would give 2.31 tokens per round without a gate = about
       break-even. **Check first:** v3 step 2 per language on our model; Russian is not in its training data.
       Hidden states are 16 KB per token (42 GB for 2.6M tokens): generate and dump on Colab, not on the rig.
15. [~] **Tooling**: kprof3 works with the deferred AllReduce since 2026-12-22 (RESULTS).
       [x] AVX: the rig has a Xeon E3-1220 v2 now (AVX + F16C, no AVX2 / FMA), build.sh is right as it is; build-rig has them on since 2026-12-23, so its files can be copied to production as they are.
       [x] (2026-12-23, `tools/spillgate.py`, baseline in `tools/spill-baseline.txt`) Spill gate: `cuobjdump --dump-resource-usage` over libggml-cuda.so after a build, fail on any Kepler kernel with
       STACK/LOCAL > 0 that was 0 before (spills silently broke moe-dedup / moe4k V6 earlier).
20. [x] (2026-12-24: (a) is a loss on paper, (b) changes numerics for < 0.1 %, (c) neutral; RESULTS "Instruction audit") Small kernel items from research v3 (checked): (a) CSA / Harley-Seal reduction of the scorer's 20 POPC per
       group to ~10 - POPC 32/clk vs LOP 160/clk, but each CSA costs ~5 LOP issue slots, so expect issue-bound
       break-even to ~-20 %; try in bench/kgsbp.cu. (b) `__expf` / `__fdividef` sigmoid in the hot glue kernels:
       fewer instructions per warp, changes numerics -> KLD. NOT a gain: masking the 28 redundant lanes of
       `kepler_gemv_q8r_hc_pre` (SIMT - the warp issues expf once for all lanes either way). (c) fatbin 35;37: K40c
       runs sm_35 cubins today (cuobjdump: 171 x sm_35 only), but moeprod with sm_37 code = sm_35 code on the K40c
       (45.9 vs 45.9 us iq4 GLU, q4_K +-1 us): only worth it for register-capped kernels (q6_K st2 ~246 regs?).
17. [x] (2026-12-22: closed, KLD against BF16 +55 % per row and the gain was overestimated, see RESULTS)
       **dense_i8: one f32 scale per row** for q8r dense weights (basalt measured int8-row vs Q8_0 on this model:
       dense KLD +0.0035, lm_head +0.0001): -6 % bytes of the q8r weights and no per-32 f16 scale convert in the inner
       loop. Needs re-quantisation from BF16 (not from q8_0) and a KLD run; also a hint for the stage-3 format (scales
       per row or per 128-256 weights).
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
       - **[x] BC4 experts: closed 2026-12-21**, driver 470 rejects the format (RESULTS).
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
- Research list (RESEARCH.md section 4, measurements with existing tools): SER threshold KLD (B), pp512 kernel profile
  (D), two-turn server prefix-cache check (E), opthr LOP variant (J).
- Wide-draft speculative (DFlash2 / ngram-mod) is blocked by the verify cost on Kepler (4 tokens = 2x one). Measured:
  ngram-mod hybrid a loss; DFlash2 45 % acceptance at n-max 2, ~1.91 tokens per round vs MTP 1.74, tensor mode
  asserts. Revisit after a 3-token pass <= ~33 ms (item 9); the tensor-mode target-feature assert is the first fix
  then. Owner wants it tried. A slot-powered draft card (P4 / T4 / GTX 1650 class, driver 470; GTX 1060 3GB on hand)
  only after that.

## Stage 1 - hardware, OS & VBIOS (owner-only checklist, never modified autonomously)
- [x] (done 2026-12-21) **Xeon E3-1220 v2 + 16 GB RAM swap** (ASUS P8B WS C206, BIOS 9922; +5-10 % total, enables `--mlock` on PLE to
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
## Stage 2b - seppia (single-model Qwen4 engine for sm_86+; BUSL-1.1: ideas only, no code)
- Taken so far: GDN decode tail (0042), sketch lm_head (0041), MoE tail before the AR (0045). Open from there:
  PLE rows via UVA (queue 14).

## Ceilings per direction (ms per token per card of ~24; "ideal" = the part free or at the physical bound)
| direction | now | ideal | ceiling | realistic |
|---|---|---|---|---|
| layer glue: small ops + launches (stage 4, first item) | ~9 | ~3-4 | ~+25-30 % | +10-15 % |
| dense q8_0 (6-bit format or SASS) | ~5.8 | ~4.2 | ~+7 % | +3-4 % |
| experts (own format or SASS) | ~2.5 | ~1.1 | ~+6 % | +2-4 % |
| AllReduce (slot) | ~2.2 | ~1.0 | ~+5 % | +4-5 % | <!-- x8/x8 done 2026-12-23: decode +0 %, prefill +6.4 % -->
| draft head on one card | ~4.5/step | ~3 | ~+4 % | +2-3 % |
| host (Xeon) | ~1.5 | ~0.6 | ~+4 % | +2-3 % |
-> the biggest architectural lever is the graph (glue), not the weight format: experts are 0.57 of 3.0 GB/token.
Gains are in t/s (24 -> 18.5 ms = +30 % t/s, -23 % latency) and overlap (launch overhead sits inside the small ops,
q8r and experts share the GEMV budget): they do not add up.

## Stage 3 - approach change: formats
- [ ] (owner decides, 2026-12-23: needs 237 MiB per card, so less context, or Q4_K down experts in 24-39, which costs quality; ~-2 % ms per round) Experts iq4_xs -> q4_K for the 24 iq4_xs gate/up layers: q4_K GLU is 21 % faster per call (41.8 vs 52.9 us
      K40m, bench/moeprod.cu) despite +6 % bytes; ~-0.27 ms/token on the K40m (~1 %), +~190 MB VRAM per card (less
      context). Needs the BF16 source (re-quantising iq4_xs -> q4_K compounds the error), then KLD vs the current Mix.
      If VRAM is tight, apply **DynaExq / MODE** hot-expert mixed precision (convert only frequently-activated experts
      to `q4_K`).
- [x] (2026-12-24: closed, see RESULTS "Instruction audit"; 0107 got the gain without a repack) Experts: lossless repack of q4_K / iq4_xs into a layout with fewer integer ops per weight (same size: VRAM has
      no room for larger experts). ~+1-3 %; earlier kernel-level attempts gave nothing (RESULTS: moe4k V3-V6).

## Stage 4 - approach change: kernels below CUDA C
- [ ] **Dependency map first** (before any fusion): dump one layer's graph per device - op, shapes, split vs mirrored,
      AR points, what could stay in registers / shared memory - and mark the fusion islands. ~81 segments per token
      are cut by the AllReduces; the natural island is AR + hc_post + rms_norm + hc_pre (the AR kernel already spins on
      host flags in-kernel, so this is partial cross-layer fusion without a whole-model persistent kernel).
      Target set from the map, not a fixed "2-3 kernels per layer"; ballpark 1255 -> 500-700 kernels per token.
      Incremental islands inside llama.cpp (like 0042 / 0045 / 0046): AR + hc_post + norm +
      hc_pre, router + top-k + shexp gate, GDN tails. A standalone Qwen4 engine (basalt's architecture, MIT) instead
      of ggml is the option past ~70 t/s plain - owner's decision, not before stage 3/4 results.
- [ ] **Main architectural lever.** Hand-fused layer glue: everything between two big GEMVs (hc_post + rms_norm + hc_pre + router + top-k +
      shexp gate) in as few kernels as possible; 1255 kernels/token x ~2.2 us + mirrored small ops ~5 ms are the target.
      Island list (research v2, estimates to verify; total 1255 -> ~450-575 launches, -3.1..-4.0 ms d0 / -4.1..-5.0
      d8192 -> ~54-57 t/s plain):
      1. **[x] 2026-12-24: 0105 for the 2-token round, +0.9 %** (15 blocks, no work queue, two grid waits; RESULTS). The estimate below was too high. Original item:
         AR bridge x80: AR + hc_post + rms_norm + hc_down_inject (+scale+silu) + hc_up + hc_pre as one kernel of 30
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
      for fragile two-ISA assembly - after the glue islands). Why ctrl-only patching gave 0 % end-to-end
      (Zhang et al., PPoPP'17 / KeplerAs): raising GK110 FFMA from 127.5 to 186.4 ops/clk/SMX requires phase-shifted
      dual-issue across 128 private + 64 shared FP32 cores, 8-insn loop alignment (`1-2-2-1` in 7-insn window), and
      manual register bank coloring (6 operand reads across 4 banks) + ~49/210 insns to hide LDS/LDG latency.
      Start by reading the SASS of the current q4_K / iq4_xs GEMV before writing any. Tool: KeplerAs (check sm_35 AND
      sm_37 round-trip first). Expected +2-4 %.
