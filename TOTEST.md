# Pending / to test

Ideas and claims that are not yet verified on the rig. Nothing here is in PLAN.md's queue until its check passes;
a confirmed item moves to PLAN.md (open work) or DONE.md (closed / refuted), with numbers in RESULTS.md.
Source of the v4 items: owner's research PDF of 2026-12-21 (`research/2026-12-21-qwen4-k40-post-0070.pdf`, written
against patches up to 0070 and the Celeron G1610). Status legend: **verified** = checked against our code / RESULTS,
**refuted** = premise wrong, **pending** = needs the named check first.

## In flight (2026-12-21)
- **0071 q8r_exact** (Gemini's unfinished commit, still uncommitted in `kepler-gemv.cu` on the rig; diff saved as
  `patches/wip-0071-q8r-exact.diff`): 5 kernels (`exact_xr` NC=1 K=2048, `exact_t2` hc_down_inject [8192 x 260],
  `exact_t2_nc2`, `multi_xr`, `multi_t2_nc2`), env `KG_Q8R_EXACT` (default on, `0` off).
  Full A/B `/opt/llm/tmp/hwab.sh` -> `hwab.log` (Xeon, alternating 0/1, 2026-12-21): **negative everywhere** -
  llama-bench tg128 53.57 -> 53.09 (-0.9 %), pp512 256.3 -> 256.0; CLI MTP 6-prompt mean 62.78 -> 62.23 (-0.9 %);
  server MTP (srvhash 3x3, r2+r3) 64.65 -> 64.37 (-0.4 %); server plain 54.87 -> 54.41 (-0.8 %).
  md5: p2 identical; p1/p3/p5 of 1 match the older references, p4/p6 of 0 do -> both differ from the old outputs only
  by argmax-tie flips, neither is "more exact" (an earlier note here claimed 0071 restores the pre-0070 numerics: wrong).
  Server draft/accept counts differ slightly (p1 147/107 vs 144/110, p2 142/112 vs 143/111, p3 same).
  Next (optional): per-kernel bit mask (`tools/q8r-exact-mask.py` patches the WIP: `KG_Q8R_EXACT` = 1|2|4|8|16, `1` =
  all for compatibility) and a llama-bench tg128 per bit; the microbench gains (230.8 vs 200 GB/s NC=1 on the K40m)
  did not survive end to end. If no single kernel wins: commit 0071 with default off (`KG_Q8R_EXACT_DEFAULT 0`) or
  drop the diff, and record the negative in RESULTS/DONE.
- **New baseline after the Xeon E3-1220 v2 + 16 GB swap** (0070, `KG_Q8R_EXACT=0`, hwab.log): **server MTP 64.65**
  (was 61.7-62.1, +4.4 %), **server plain 54.87** (was 53.71, +2.2 %), CLI MTP p1 62.55 (60.69) / p2 67.22 (64.22) /
  6-prompt mean 62.78, tg128 53.57 (50.26, +6.6 %), pp512 256 (~250), pp4 ~96 (noisy +-10). K40m now PCIe Gen3 x16,
  K40c still Gen2 x4 (white slot 00:06.0). PLAN.md Status is still the Celeron numbers - update it with this. Not yet done from the Stage 1 checklist: NVreg_EnablePCIeGen3 / StreamMemOps, GRUB flags,
  setpci, AVX rebuild, PLE resident in RAM.
- **PLE resident in RAM** (owner 2026-12-21, disk IO-pressure alert): `per_layer_token_embd` is 10.7 GiB IQ4_NL, read
  through mmap -> majflt during decode. Test `--no-mmap` (anonymous CPU buffer, ~11 GB of 16 GB RAM): RSS, free RAM,
  swap, server t/s; then the systemd unit. Note: the IO alert during A/Bs comes from reloading the 31 GB model per run
  (page cache < model), not from decode.

## v4 claims to check first (cheap, no BF16 needed)
1. **TMU int8 dequant: `tex1Dfetch<float4>` with `cudaReadModeNormalizedFloat` for q8r weights** (PDF priority 1,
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
3. **BC4 / RGTC1 experts through the TMU** - PDF says unusable (needs CUDA 11.5 + driver R495; driver here 470.256.02)
   and 16.4-17.1 dB SQNR (< IQ4_XS 19.99). Pending: `cudaMallocArray` with SignedBlockCompressed4 in `bench/tmuq8.cu`;
   if it fails -> close PLAN item 25's BC4 bullet as refuted.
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
