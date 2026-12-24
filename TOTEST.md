# Pending / to test

Ideas and claims that are not yet verified on the rig. Nothing here is in PLAN.md's queue until its check passes;
a confirmed item moves to PLAN.md (open work) or DONE.md (closed / refuted), with numbers in RESULTS.md.
Source of the v4 items: owner's research PDF of 2026-12-21 (`research/2026-12-21-qwen4-k40-post-0070.pdf`, written
against patches up to 0070 and the Celeron G1610). Status legend: **verified** = checked against our code / RESULTS,
**refuted** = premise wrong, **pending** = needs the named check first.

## In flight (2026-12-21)
- **q8r_exact** (old WIP 0071) - closed 2026-12-21: negative everywhere, dropped from the tree (RESULTS).
- **New baseline after the Xeon E3-1220 v2 + 16 GB swap** (0070, `KG_Q8R_EXACT=0`, hwab.log): **server MTP 64.65**
  (was 61.7-62.1, +4.4 %), **server plain 54.87** (was 53.71, +2.2 %), CLI MTP p1 62.55 (60.69) / p2 67.22 (64.22) /
  6-prompt mean 62.78, tg128 53.57 (50.26, +6.6 %), pp512 256 (~250), pp4 ~96 (noisy +-10). K40m now PCIe Gen3 x16,
  K40c still Gen2 x4 (white slot 00:06.0). PLAN.md Status is still the Celeron numbers - update it with this. Not yet done from the Stage 1 checklist: NVreg_EnablePCIeGen3 / StreamMemOps, GRUB flags,
  setpci, AVX rebuild, PLE resident in RAM.
- **PLE resident in RAM** - closed 2026-12-21 (owner: leave RAM for context / prompt cache). +0..2.5 % on new text only,
  1.7-2 GB RAM left, swap used (RESULTS). PLE stays on demand-read mmap.

## v6 claims (`research/2026-12-23-report-post-0091.md`, written against 0091)
Checked against our code and RESULTS on 2026-12-23. "Measure" = the named check comes before any kernel work.

| claim | our check | status |
|---|---|---|
| Q6-A smaller AllReduce wire for the prefill, -246 ms per 1024 tokens | right direction; the ceiling of half size is ~190 ms (RESULTS) | **done**: 0092, int16 +5.4 %; its claim that int8 per 32 values beats FP16 is refuted (KLD 0.0089 vs 0.0069) |
| Q9-2 MTP head only on the end of a long prompt | the head runs over the whole prompt in ubatches of 128; the draft never needs all of it | **works with the start kept**: first 1024 + last 4096 tokens, prompts -6.6 % time, same generation speed (RESULTS) |
| Q5-A union of the cell lists of neighbouring queries | its premise (75 % of the time is K/V decoding) does not fit our count: ~4.5-6 bytes of shared memory per FMA is the limit | **closed 2026-12-23**: 1.4 / 1.9 / 2.7, no gain (RESULTS) |
| Q4-A hot experts: decode once + SGEMM | the experts are skewed enough (59-67 % of the pairs in full tiles of 64), but cuBLAS is not faster than our kernel there | **closed**, RESULTS |
| Q9-4 hot experts in Q4_K (~47 MiB) | top 50 cover 76-82 % of the second half of the same text | at most ~1.5 % per round and two formats in one tensor: not planned |
| Q9-3 hc_post + norm in one prefill kernel, -40..-60 ms | plausible, estimate only; 0101 already made hc_post cheaper | open |
| Q9-1 one cell list for all verify tokens | changes the result, needs a KLD run | later |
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
| gates used one 16k chunk of code | true; use code + prose + Russian and an error over chunks. Floor of a change in rounding order: 0.0012-0.0016 |
| no joint KLD of decode kernels, sketch and the rest of the production settings | **done** 2026-12-23: kernels at the noise floor, q8_0 K/V is the only measurable part (RESULTS) |
| head after suffix drafts: 5+ tokens to catch up on, no cached graph, ~8 ms | split into fours: no gain (RESULTS), closed |

## v5 claims (research PDF of 2026-12-21, `research/2026-12-21-verify-cost-and-mtp-acceptance.pdf`)
Its 88-103 t/s target is an estimate with a 1.5 ms draft step and 2.5 ms per extra verify token. Its round model gives
~25.7 ms for today's n-max 1, measured ~27.5 ms. Checked against our code and RESULTS:
1. **B2 chain-tuned MTP head** - tested 2026-12-22 (RESULTS): n-max 1 stays fastest (64.9 vs at most 63.5 t/s). v3 makes n-max 2
   3 % faster; it pays once a 2nd draft costs < ~6.9 ms per round (now 9.2). Retest after any verify-cost patch.
   Retest on 0073: v3 n-max 2 gate 0.9 64.5 vs 66.0 t/s stock n-max 1; ~0.8 ms per round short of break-even.
   With 0075: 65.1 vs 66.2 t/s; ~0.5 ms per round short.
   Later option: train on our own target's outputs (recipe and dump tool on the card).
2. **A2 expert dedup**: useful criterion, dedup wins only if unique-byte share u(n) < bandwidth ratio r(n). Ours: 19-27 %
   repeats at 2 tokens -> u(2) = 0.73-0.81; the first attempt was -3 %. Measure u(3), u(4) first, then x-in-smem microbench.
   x-in-registers microbench done 2026-12-22 (RESULTS): ~0.6 % per round at our 3-4 shared of 8, not integrated.
3. **B3 adaptive length**: `KG_MTP_P_NEXT` already gates on top-1; entropy gate + offline simulator on logged
   (p, entropy, accepted) is new and cheap. Do it after 1.
4. **B5 block verification** (T > 0 only): needs the draft's true sampling distribution; check it against the sketch lm_head.
5. **A3 TreeWY GDN / B4 micro-trees**: low priority; needs the GDN share of the 1 -> 4 token delta from a real profile.
Already done or refuted here:
- A1 float-bias int8 decode shared by all tokens = 0064 plus the multi-column q8r kernels; we have no dp4a / VMAD path. The LOP-mask
  variant is not cheaper: LOP and PRMT have the same measured rate (~93 ops/clk/SMX, RESULTS "integer rates re-measured").
- A4 hyper-connection fusion, graphs per batch width, register caps: done (0046 / 0060 / 0058). B1 Dec-7 head: tested, no gain at n-max 1.
- "cc 3.7 = half a K80" is wrong for our K40c: 15 SMX with 128K registers.

## v4 claims to check first (cheap, no BF16 needed)
1. (**closed 2026-12-22**: exact, but 8-10 % slower inside the production 2-token kernel, `bench/q8tex.cu`, see RESULTS.)
   **TMU int8 dequant: `tex1Dfetch<float4>` with `cudaReadModeNormalizedFloat` for q8r weights** (PDF priority 1,
   +1-2 % plain / +3-6 % with dense_i8 and on verify NC=2..4). Pending: `bench/tmuq8.cu` (ldg + 0x4B000000 vs tex,
   [6144 x 2048], NC=1/2/4, both cards) - exactness of c/127 (PDF says exact; `(c/127)*127 == c` is not guaranteed in
   fp32 -> expect a gate by KLD / greedy match, not md5), and throughput (16 TMU/SMX = 64 weights/clk/SMX vs ~20
   needed at 260 GB/s). Also: Q8_0 from GGUF must not contain -128 (scan the dense Q8_0 tensors); `__ldg` and tex share
   the read-only cache, so x must stay in registers/smem or come through `ld.global.cg`.
2. **Verify-pass expert dedup with x tiles in shared memory** (PDF priority 2, est. -1.2 ms pp2 / -2.7 pp3 / -4.5 pp4,
   +3-6 % MTP). Verified premise: our own `KG_DUMP_IDS` measurement (RESULTS "Verify-pass expert overlap": 19-27 % of
   expert decodes are repeats at 2 tokens) and the earlier -3 % negative (RESULTS "Negative: verify-pass expert
   dedup": spills + doubled x traffic; x-in-smem variant "not pursued"). The PDF's numbers are an upper bound.
   Next: microbench in `bench/moeprod.cu`, x[NC][256] smem tile, 2-4 KB, STACK:0, NC=2..4, then end-to-end.
3. **BC4 / RGTC1 experts through the TMU** - **closed 2026-12-21**: the API rejects the format on driver 470 (RESULTS).
4. **Expert runtime repack (PDF priority 5)**: (a) IQ4_XS `I2F.S8 -> 0x4B000000` (17.81 -> 14.50 SMX cycles per 8
   weights) - **refuted as a speed item**: IQ4_XS has had no I2F since 0021 (`kg_iq4nl_lookup<BIASED>` + `KG_B2F16`,
   0.5 + u/65536 by one PRMT); switching to 0x4B000000 would only matter for precision (like 0064), not speed.
   (b) SoA pre-unpacked Q4_K scales/mins (claims -25 % header ALU, +1-2 % VRAM) - pending a `bench/moeprod.cu` number;
   VRAM is ~11.6 of 12 GB per card at `-c 32768`, so the extra must fit.
5. **Time budget 18.62 ms (dense q8r 6.80, MoE 3.55 plain / 7-14 verify, glue 2.27, AR 1.44, GDN 1.38, host 1.00,
   QSA 0.75)** - analytic (0035 profile minus later patches), not a profile: kprof3 deadlocks with 0046. Pending a real
   per-op profile (PLAN item 15 fix) before using it to rank work.

## v4 items that need bigger work (already in PLAN.md, refresh only)
- **AR-bridge mega-kernel x80** (Stage 4 island 1): PDF lowers the estimate to -0.8..-1.3 ms/token after 0060/0064.
- **Remaining QSA glue** (Stage 4 island 3): Q/K RMSNorm + partial M-RoPE + KV write (cpy_k/cpy_v) + sigmoid gate, ~60-80
  launches/token (-0.3..-0.45 ms). Smaller parts from the Gemini chat: gate `cpy_scalar` (cont of the gate view) +
  `unary_gated`, `FILL` + `lightning_indexer` (weights are a FILL constant -> pass it to the vec kernel), BF16
  `index_k` + `index_q` (sibling GEMVs on the same input, like 0070). Note: skipping the gate `cont` on the CUDA side
  is unsafe (gallocr reuses `Qcur_full` after it) - do it in the graph (sigmoid on the strided view; the unary+mul
  fusion already has a 3-D strided path).
- **Online acceptance calibrator + Dec-7 head on n-max 2** (PLAN item 23): PDF break-even: 2nd draft pays when
  P(both survive) > 0.665 (~0.60 after expert dedup). The Dec-7 grafted GGUF (`...-mtp1207.gguf`) was deleted from the
  rig on 2026-12-17 - re-graft (stock MTP head from TrueNAS `ai-models/gguf/qwen4-35b-a3b-unsloth/` or HF) first.
- **Shape autotuner + selective sm_37 fatbin + spill gate** (PLAN items 11, 15, 20): nothing new.
- **SAM**: PDF ceiling 99 t/s at n=3 today, ~111 after dedup; try a wider SAM window (multi-turn history, RAG) with
  SAM_MIN >= 12.
- **DFlash2**: stays a loss until pp3 < ~28-30 ms (needs > 2.28 tokens/round at today's pp3 33.71 ms + 2.5 ms draft).

## v4 items that need the official BF16 checkpoint (~70 GB download, KLD gate < 0.005)
- **dense_i8**: one f32 scale per row from BF16 (PLAN item 17; basalt: +0.0035 KLD dense, +0.0001 lm_head, -5.9 %
  dense bytes, no per-32 scale in the inner loop). hc_* in int8 group 128/256 (SQNR 41.12 / 39.86 dB vs Q8_0 43.80).
- **24 IQ4_XS gate/up layers -> Q4_K** (Stage 3; Q4_K GLU 41.8 vs 52.9 us on the K40m, ~-0.27 ms plain, +~190 MB VRAM
  per card) or selective hot experts only (DynaExq / MODE - papers not checked).
- **FWHT-256 + Q4_1 (gs 64/128) Kepler-native expert format**: online FWHT of x per layer (< 2 us), one PRMT per
  weight, 5.67 SMX cycles vs IQ4_XS ~17.8 (PDF model), synthetic SQNR 21.00 dB (gs64) / 20.08 (gs128). No KLD on this
  model exists -> KLD gate first. down_exps (K=512) input is per expert -> FWHT per expert there, check the cost.

## v4 hardware (owner only, Stage 1 in PLAN.md)
- PDF model for Xeon + Gen3 x8/x8: 58.1 plain (+8.2 %), ~67 MTP fresh, ~82 SAM edit. Measured so far with Xeon only
  (K40c still Gen2 x4): tg128 +6.6 %. **Conflict:** the PDF's main interconnect lever is x8/x8 (black + blue slots),
  but RESULTS "Slot swap test" records that the K40c blower cooling does not fit that layout - needs a cooling solution
  (owner: possibly a printed duct / bracket) before it can be tested.
- VBIOS OC/UV: +10-18 % estimated; K40c is GK210 (cc 3.7) - own ROM per card, never cross-flash, abort on any KBT parse
  anomaly, PL <= 240-245 W/card on the 700 W PSU, T < 70 C.

## v4 prefill / long context (pending a pp512 profile)
- Chunked FP32 WY-GDN (C=64, arXiv 2412.06464): dense SGEMM, 44.6 FLOP/byte, est. ~11 ms per 512 tokens per card.
- KV int8 for the 10 QSA layers (PLAN item 13; basalt +0.0016 KLD chat), needs a q8_0 rows instance of the sparse FA.
- `-ub 1024/2048` + server prefix-cache check on 2 assistant turns (PLAN item 12).

## v4 rejects (keep out of the plan unless new evidence)
- DFloat11 / NeuZip (BF16 exponent coding; ~40 % slower at batch 1 even on A100; our weights are not BF16).
- BC4_SNORM experts (see check 3).
- 5/6-bit dense q6r/q5r (closed by our KLD gate 2026-12-18, DONE.md).
- W4A4 / q8_1 activations (basalt: KLD 0.0718 -> 0.1074; no dp4a on GK110).
- TEAL activation sparsity (needs K-major q8r; risk of SER-like failure; at most a 1-hour KLD test).

## Answered 2026-12-23: why another memory layout changes texts
- `hc_up + HC_PRE` fuse depending on where the output lies in memory (RESULTS, 0082). Test layout changes with `KG_HC_FUSE=0`.
  `bench/qsa-glue.diff` was not run again with it; it was neutral in speed anyway.
