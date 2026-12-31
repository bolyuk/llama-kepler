# Results (Tesla K40c, VM 105, upstream 1c67757 + patches)

Device: CUDA runtime reports **cc 3.7** for this K40c (GK180). Read ceiling (`bench/bw.cu`, float4 __ldg):
213 GB/s ECC on → **260 GB/s ECC off** (ECC disabled 2026-12-14, VRAM 11441 → 12206 MiB).

## Baseline llama.cpp (patch 0001 only), Q4_K_M, -ngl 99, llama-bench
| model | pp512 t/s | tg128 t/s |
|---|---|---|
| Qwen3.5-4B | 277 | 21.8 |
| Qwen3.5-9B | 142 | 13.3 (ECC off: 13.3 — kernel-bound, not DRAM-bound) |
| gemma-4-12B | 103 | 8.7 |
App clocks 745→875 MHz and CUDA graphs on/off: no change.

## Qwen3.5-9B tg profile (test-export-graph-ops + test-backend-ops perf, ECC on)
MUL_MAT 71.2 ms of 78.6 ms per token (90.6%); lm_head (q6_K 4096×248320) 9.7 ms. q4_K mmvq ≈ 60–67 GB/s, q6_K ≈ 86–99 GB/s.

## bench/gemv_q4k.cu (ECC off), GB/s, rel. error vs fp64 CPU ref ≈ 1–2e-6
| K × N | llama mmvq | v1 R4NW4 | v2 R4NW8m2 |
|---|---|---|---|
| 4096 × 4096 | ~60 | 105 | 120 |
| 4096 × 12288 | ~63 | 122 | 163 |
| 12288 × 4096 | ~67 | 130 | 149 |
| 2048 × 512 | – | 45 | 48 (launch-bound) |
| 4096 × 248320 | – | 132 | 179 |
v2: nibble → float via one `__byte_perm` (0.5 + q/256, offset removed with Σx), branch-free 6-bit scales, magic u8→float.

## Patch 0003: Kepler q4_K GEMV in llama.cpp (ECC off), tg128 t/s, `GGML_CUDA_KEPLER_GEMV=0/1`
| model (Q4_K_M) | mmvq | kepler-gemv | gain |
|---|---|---|---|
| Qwen3.5-4B | 21.9 | 30.5 | +39% |
| Qwen3.5-9B | 13.4 | 19.9 | +48% |
| gemma-4-12B | 8.7 | 16.8 | +94% |
(First version, q4_K only. Current state below.)

Quality, Qwen3.5-9B, llama-perplexity `-c 256 -ub 1 --chunks 6` (every token through the GEMV path), base = mmvq:
mean KLD 0.00045, 99.9% KLD 0.0098, same top-1 99.5%, PPL ratio 1.0006 ± 0.0012.
(Greedy text diverges after a few tokens: near-tie flips between q8_1-quantized x in mmvq and exact F32 x here.)
(The abort on the missing nc converter for K-quants in the cuBLAS path is fixed in 0005: gather + contiguous convert.)

## Current state (patches 0001-0027), tg128 / pp512 t/s, K40c ECC off, app clocks 875 MHz
| model (Q4_K_M) | baseline tg | now tg | now tg, `GGML_CUDA_GRAPHS_PRE_VOLTA=1` | pp512 |
|---|---|---|---|---|
| Qwen3.5-4B | 21.8 | 36.6 | **37.6** (+72%) | 275 (unchanged) |
| Qwen3.5-9B | 13.3 | 24.4 | **24.9** (+87%) | 141 |
| gemma-4-12B | 8.7 | 16.6-16.9 | **17.4** (+100%) | 101 |
Clocks matter now that the GEMVs are partly compute-bound: 9B at 745 MHz = 21.4, at 875 MHz = 23.5 (same build).
Power peaks ~210-222 W at 76-77 C (pp512 / lm_head-heavy runs); a 180 W cap costs ~10% tg (SW power cap throttling).

Kepler GEMV per type (GB/s, single token, K40c): q4_K 120-160, q5_K 106-126, q6_K 113-160, q8_0 125-166 (marginal ~200),
iq4_xs (MoE) ~1.7x mmvq. mmvq on Kepler: q4_K 60-67, q5_K 65-72, q8_0 50-105.
Fixed cost per op ~13-15 us in `test-backend-ops perf` (launch + sync; a 590 KB L2-resident q4_K GEMV takes 15 us).

Quality, Qwen3.5-9B (q4_K + q5_K + q6_K + q8_0 paths), llama-perplexity `-c 256 -ub 1 --chunks 6`, base = mmvq:
mean KLD 0.00065, PPL ratio 1.0006 +- 0.0013, same top-1 98.95%. CUDA graphs on/off: identical PPL.
`test-backend-ops` MUL_MAT / MUL_MAT_ID for q4_K, q5_K, q6_K, q8_0, iq4_xs; ARGSORT, TOP_K, TOP_K_MASK: all pass.

### Notes per patch
- 0007/0008: q5_K shares the q4_K template (5th bit ORed into the nibble bytes before the PRMT). Block header (d, dmin,
  scales) as one 16-byte `__ldcg` instead of four `__ldg`: +5%. Tried and rejected: qs through L2 only (-7%), R=8 (-15..-25%).
- 0009: q8_0 blocks are 34 bytes (2-byte aligned): 64-block chunks (2176 B) loaded coalesced, staged in shared memory, each
  lane takes 2 blocks; I2F.S8 conversion. Rows per warp 4/2/1 by matrix size (few-row matrices need more warps).
  Narrow q4_K/q5_K variant (each 8-lane group owns whole rows) for < 8 blocks per row: Qwen4 expert down projections 78 -> 41 us.
- 0010: bitonic argsort read keys through an index from global memory at each of its 36 stages: 42 -> 29 us (256 cols).
- 0011: iq4_xs codebook through `__byte_perm` (like upstream get_int_from_table_16), then I2F.S8: 88.7 -> 52.7 us.
- 0012: CUDA graphs are disabled upstream below Volta; on the K40 they give +1.5-3% tg, so it is an env opt-in.
- Gap: q6_K with an odd block count per row (gemma K=3840) still goes to mmvq (rows alternate 4/2-byte alignment).

## Qwen4-35B-A3B (abliterated "Mix" GGUF from the gaming PC, 33.1 GB) per-token projection
The model does not fit one K40 (12 GB) and VM 105 has 8 GB RAM, so it is profiled op by op: `test-export-graph-ops` on a
sparse copy (real 128 MB header + hole; `no_alloc` never reads tensor data), then `test-backend-ops perf` on those ops.
Quant mix: attention / shared / dense = q8_0, experts mostly iq4_xs (+ q4_K / q5_K), lm_head q6_K, token embedding iq4_nl.
| state | sum of ops per token | of which MUL_MAT + MUL_MAT_ID |
|---|---|---|
| q4_K/q6_K kernels only | 53.0 ms | 34.3 ms |
| + q8_0, narrow, argsort | 46.6 ms | 27.4 ms |
| + iq4_xs | **44.1 ms (~22.7 t/s)** | 25.7 ms |
On the 3-GPU rig with a layer split the sum stays about the same (the cards run one after another). For 9B the sum of
ops (44.6 ms) is close to the real figure (41 ms), so this is a fair estimate before MTP / speculative decoding.
`GGML_OP_CUSTOM` (QSA `indexer_sel` when n_group > 0) cannot be replayed from a test file (its op_params hold a host
function pointer -> segfault in test-backend-ops); it is excluded from the profile.
Biggest remaining items: ~1000 small non-matmul ops (~18 ms), q8_0 [2048 x 12288] 4.8 ms, lm_head 2.8 ms.

### Patches 0013/0014 and the real-model check
- 0013: q8_0 GEMV with few long rows (e.g. [12288 x 2048] down projections at R=1 still left SMXs idle) splits K over
  4 warps and reduces in smem (`KG_Q8_KS` / `KG_Q8_R` env overrides for experiments).
- 0014: **grouped MoE GEMM for prefill** (`MUL_MAT_ID`, q4_K / q5_K / iq4_xs, ne11 > 1). Upstream on Kepler loops over
  experts on the host (2 syncs + one cuBLAS SGEMM each). Now: `mm_ids_helper` sorts the token/slot pairs into 64-column
  expert tiles, one launch, each 128-thread block dequantizes 64 rows x 32 k into smem (thread = half a sub-block of one
  row), gathers 64 x-columns as float4, 8x4 FMA register tile per thread, next K step prefetched in registers.
  Qwen4 prefill MoE op (512 tokens): iq4_xs 8.62 -> 4.97 ms, q4_K 8.15 -> 5.23 ms. First version (128 x 16 tiles) was
  slower than the old path (10.6 ms): 16 columns do not amortize the dequantization. `GGML_CUDA_KEPLER_MMID=0` = old path.

Real run, Qwen4 8-layer mini model (`q4mini-8L.gguf`: first 8 layers of the real GGUF, 5.2 GB, PLE table left on the CPU
via mmap with `-ot per_layer_token_embd=CPU` since it is read row by row), K40c, `-fa 1`, graphs on:
| | pp512 | pp2048 | pp2048 `-ub 2048` | tg64 |
|---|---|---|---|---|
| before 0014 | 570 | 645 | - | 100 |
| 0014 | 750 | 960 | **1191** | 100 |
Op-sum calibration vs this real run: real ≈ 0.89 x the `test-backend-ops perf` sum (harness adds ~2 us per op), so the
44 ms/token projection is ~39 ms → **~25 t/s tg for the full 40-layer model before MTP**; prefill ≈ 1191 x 8/40 ≈ 240 t/s.

### test-backend-ops artifacts when replaying ops from a file (checked, not real bugs)
- `GGML_OP_CUSTOM`: segfault (host function pointer in op_params).
- SQRT / GATED_DELTA_NET NaN, CPY ERR=inf: random inputs outside the op domain.
- TOP_K "fail": the generic file test compares order; the built-in `test_top_k` ({1088,2048}, k=512) compares sets and passes.
- FLASH_ATTN_EXT illegal address on replay only; real pp512 at depth 1536 / 3584 runs fine.

### Patches 0015-0018 (second night)
Found with a small `LD_PRELOAD` kernel profiler (`bench/kprof.cpp`: cudaEventRecord around every cudaLaunchKernel,
per kernel + grid; nvprof from CUDA 11.8 segfaults on driver 470, ncu/nsys do not support Kepler). It sees the real
fused graph, unlike the op-by-op replay: 8-layer Qwen4 slice = 376 launches / token, GPU busy 8.9 of ~10 ms.
- 0015 get_rows: one warp per row for rows <= 256 wide (the block-per-row kernel idled half of each block and ran
  4096 tiny blocks in latency-bound waves): QSA KV gather [128 x 4096] f16 86 -> 25 us, [128 x 1088] 26 -> 9.5 us.
- 0016 q8_0 GEMV: 2-3 columns (MTP / speculative verification), weights converted once for all columns:
  [4096 x 14336] 2 cols 451 us vs mmvq 512. At 4+ columns the per-lane-block x loads (128 B apart across a warp)
  saturate the texture path and mmvq stays. R (rows per warp) 4 -> 2: never slower, [4096 x 2048] 66 -> 59 us.
- 0017 gated_delta_net: lanes own 4 consecutive state rows -> float4 state/k/q accesses: 42.6 -> 34.5 us per layer.
- 0018 **sparse flash attention below Turing**. QSA (Qwen4) wants FA over K/V row lists, which the CUDA backend
  supports only with the MMA kernel ("Flash Attention over K/V rows not supported" in the log) -> llama falls back
  to a dense mask over the whole cache, so tg fell with context. The tile kernel already had a sparse instance
  (mask compacted to row lists, only selected cells loaded), compiled and launched for HIP only. Enabled for
  NVIDIA without MMA, 1-4 queries, when <= 1/3 of the cache is selected (`GGML_CUDA_FA_SPARSE=0` = old path).
  D 256 / GQA 12 / 2048 selected / 1 query: 16k 706 -> 197 us, 32k 1398 -> 217 us, 64k 2772 -> 256 us.

Qwen4 8-layer slice (2 of its layers are attention), tg64 t/s vs context depth:
| depth | 0 | 4k | 16k | 32k |
|---|---|---|---|---|
| dense FA (before 0018) | 101 | 96.1 | 88.1 | 80.2 |
| 0018 | 101 | 96.1 (dense, half the cache selected) | **95.2** | **93.5** |
Full model has 10 attention layers: at 32k this is ~9 ms/token less (dense attention would cost ~+10 ms there).
Rejected: forcing the FA vec kernel (225 vs 145 us tile at 4k), iq4_xs GEMV with one 8-lane group per row
(53-67 vs 52.6 us), GDN with 1/2 warps per block (no change).

Quality after 0015-0018, Qwen3.5-9B Q4_K_M, `llama-perplexity -c 256 --chunks 6 -ub 1` (decode path) vs a CPU-only
reference (`CUDA_VISIBLE_DEVICES=` for the base): KLD 0.0040, same top 98.2% (stock mmvq path: 0.0042, 98.0%).
Note: `-ngl 0` is not a CPU reference in a CUDA build (big matmuls are still offloaded -> KLD exactly 0).

MTP (`--spec-type draft-mtp`) runs on Kepler: mechanics OK on the slice (its acceptance is meaningless there, ~1%,
since the MTP head gets the wrong hidden state). Per-pass cost vs 1 token: 2 tokens 1.2-1.35x, 3 tokens 1.45x,
4 tokens 1.8x (experts scale with tokens, lm_head runs per draft). Estimate for the full model at ~75% acceptance:
+20-30% tg; needs the rig to measure.

### Patches 0019-0020
- 0019 q8_0 GEMV: the R=2 vs R=4 choice is derived from the device SM count instead of K40c constants
  (a K80 die has 13 SMX, not 15), so the wave math holds on both cards.
- 0020 q6_K GEMV for 2-4 columns: lm_head is q6_K and runs once per MTP draft token. x for all columns stays in
  registers and each weight block is dequantized once. [4096 x 14336]:
| cols | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| mmvq (stock) | - | 635 | 897 | 1174 |
| 0020, us | 349 | **505** | **614** | **745** |
  Tuning: R=4 rows/warp, 4 warps, minBlocks 2. R=8 hits the 255-register cap (and spills at 4 cols): 539/632/806.
  R=2: 638/875/999. All MUL_MAT / MUL_MAT_ID test-backend-ops cases pass.

### Patches 0021-0025 (fewer conversions, fewer launches)
Finding: the single-token q8_0 / iq4_xs GEMVs were partly bound by the int8 -> float conversion. Measured on the K40c
(`bench/ops.cu`): PRMT ~64/clk/SMX, FFMA ~150, I2F.S8 32. MoE iq4_xs 8 x [2048 x 512]: 51 us, with the arithmetic
removed 27 us, with nothing but loads of the same bytes (`bench/tlb.cu`, also rules out TLB misses for scattered
experts) 24 us.
- 0021 q8_0 / iq4_xs: byte biased to unsigned, float 0.5 + u/65536 by one PRMT, offset removed with sum(x).
  q8_0 [2048 x 12288] 158 -> 140 us, [2048 x 8192] 109 -> 98; iq4_xs MoE 52.5 -> 51.2. Slower in the K-split and the
  multi-column kernels (kept on I2F there). KLD vs CPU unchanged (4B requantized Q8_0 0.00073 -> 0.00075, IQ4_XS 0.0049).
- 0022 q8_0 small matrices (< 4 MB): 4-warp blocks, 5 per SMX (the 2 KB/warp staging buffer capped 8-warp blocks at 2);
  K split with 2 rows per warp. Qwen4 hc up [256 x 8192] 24.2 -> 21.0 us, hc down [8192 x 260] 24.0 -> 22.4.
- 0023 **gate/up/SWIGLU fusion** in the Kepler GEMV (upstream fuses only in mmvq/mmvf, from Volta on): one x load for
  both matrices, silu(gate)*up in the epilogue. MoE 2 x 51 + 6 -> 78 us, shared expert 2 x 13 + 6 -> 20 us.
- 0024 shared-expert gate (one-row F32 MUL_MAT, SIGMOID, MUL, ADD) -> one kernel.
- 0025 q8_0 GEMV epilogue: SCALE + SILU of the leading rows (Qwen4 hc_*_down_inject) -> one launch instead of three.
Qwen4 8-layer slice, kernel launches per token 376 -> ~276; tg128 (graphs on) 101.7 -> ~107.5 t/s.
Tried and dropped: issuing two K steps of loads at once for short MoE rows, next-chunk register prefetch for q8_0,
R = 4 in the q8_0 K split, PRMT in the multi-column q8_0 (2 cols 452 -> 489 us).
Qwen3.5-9B KLD (decode path, same base as before): 0.000645, top-1 98.95% - unchanged.

### Patches 0026-0027 (lm_head and MoE gate/up)
- 0026 **q6_K rows staged in shared memory.** The per-word q6_K GEMV needed 6 LDG.32 per row and block (11 for the
  2-byte aligned odd 210-byte blocks); that load count capped it: lm_head [2048 x 248320] 149 GB/s, and still only
  181 GB/s with the arithmetic removed. Now a warp copies 8 blocks (1680 B) of a row with 4 LDG.128 into shared memory
  and decodes from there, x stays in registers over the warp's rows, the next row is prefetched. 8-byte shared memory
  banks (+8%: the lane groups read word runs at offsets 0/16/105/121). K40c, us: lm_head 2048 x 248320 2799 -> 2320,
  4096 x 248320 5433 -> 4586, 12288 x 4096 312 -> 280, 4096 x 1024 39.7 -> 33.6, 2048 x 512 16.7 -> 11.5.
  Qwen4 slice tg128 107.3 -> 113.1 t/s, Qwen3.5-9B 24.9 -> 25.7; 9B KLD unchanged (0.000645). `KG_Q6_ST=0` = old kernel.
- 0027 iq4_xs: codebook bytes used in lookup order (2 PRMT per 8 weights less), 4-warp blocks x 4 per SMX.
  MUL_MAT_ID 8 x [2048 x 768] 71.7 -> 67.3 us; Qwen4 MoE gate/up 91 -> 84 us per layer. MoE kernel times depend on
  which experts the tokens pick (L2): compare them only over the same tokens.
Tried and dropped: plain `ld.global` for q6_K weights (4.4 ms), per-row precomputed d*sc floats, deeper prefetch
(spills); LDG.128 staging for q8_0 (no gain: its 17 LDG.32 per chunk are already fully coalesced, and the second
register array made the MINB=5 variants spill); 8-byte banks for the other kernels (no change).
Open: q8_0 [2048 x 12288] at 187 GB/s - a warp loads, waits and decodes its rows in lockstep (one 2176-byte chunk per
row at K = 2048); a sequential-rows kernel with next-row prefetch is on branch `wip-q8-seq`, untested.

## Bare-metal rig: K40m (cc 3.5) + K40c (cc 3.7), full Qwen4-35B-A3B (2026-12-15)
Host: Celeron G1610 (PCIe 2.0, no AVX), 4 GB DDR3. K40m in the CPU x16 slot, K40c in a PCH x4 slot. ECC off on both.
Model `Qwen4-35B-A3B-abliterated-Mix-33G.gguf` (attention/GDN/hc q8_0, experts iq4_xs/q4_K/q5_K, lm_head q6_K),
`-ngl 99 -fa 1 -ot per_layer_token_embd=CPU`, `GGML_CUDA_GRAPHS_PRE_VOLTA=1` (without it tg 29 -> 22).
- llama-bench: **tg128 29.2 t/s, pp512 143**. `-ts` K40m/K40c: 50/50 29.18, 45/55 29.38, 41/59 OOM.
- llama-server, 256 tokens: 28.0; `--backend-sampling` 29.2 (skips the 1 MB logits copy per token).
- MTP (`--spec-type draft-mtp`) is a net loss here: n-max 1 25-27.5 t/s at 44-55 % acceptance, n-max 2 18-23.
  A 2-token verify step costs ~1.6x a 1-token step (57 vs 36 ms). With `--backend-sampling` acceptance collapses
  after the first request (82 % -> 2-15 %, also with `-np 1`) - an upstream state issue.
- 0028 q4_K/q5_K launch config per compute capability: cc 3.5 has half the registers per SM, so the cc 3.7 config
  (R4 NW8 MINB2) runs at half occupancy there; R4 NW2 MINB10 on cc 3.5: Qwen3.5-9B tg K40m 22.51 -> 23.30.
  q6_K on cc 3.5: no better config (x alone holds ~80 registers; lower caps spill).
Where a full-model token goes (`bench/kprof.cpp`, now with per-device event pools for multi-GPU):
34.8 ms wall, ~31.5 ms GPU time in graphs, ~1290 kernel launches. Weights read per token: 3.0 GB (8 of 256 experts)
-> 11.6 ms at 260 GB/s, i.e. ~95 GB/s effective now. Mid-size q8_0 GEMVs (~2 MB matrices, 20-70 us, 70-100 GB/s,
latency-bound) ~10 ms/token; attn_qkv_gate q8_0 [2048 x 12288] 187 us (143 GB/s) x 30 = 5.6 ms; ~600 kernels under
15 us ~3-4 ms; f32 router `ffn_gate_inp` 84 MB/token at 88 GB/s.

### Patch 0029: q8r - q8_0 weights repacked per row (full Qwen4 tg 29.45 -> 34.71 t/s)
Cost of a graph node on a K40 (`bench/gnode.cu`): 1.7-2.9 us for small kernels, so the ~1290 launches/token are ~3 ms;
the rest is kernel efficiency. q8_0 blocks are 34 bytes (2-byte aligned), so every q8_0 kernel stages its chunk in
shared memory, which caps resident warps. Repacked row `[d_0..d_{nb-1}][qs_0..qs_{nb-1}]` (same size, qs 16-byte
aligned for nb % 8 == 0) lets a lane read a block with two LDG.128. Standalone (`bench/q8r.cu`, graph of 200 launches,
us, K40c / K40m, plain read of the same bytes in brackets):
| matrix [K x N] | old q8_0 | q8r | read |
|---|---|---|---|
| attn_qkv_gate [2048 x 12288] | ~140 | 109 / 125 | 107 |
| attn_q [2048 x 8192] | ~128 | 75.5 / 86.6 | 73 |
| ssm_out [4096 x 2048] | ~67 | 43.7 / 46.5 | 38 |
| hc_down_inject [8192 x 260] | 22.4 | 17.1 / 16.8 | 12 |
| hc_up [256 x 8192] (narrow) | 21.0 | 14.5 / 15.7 | 12 |
Repacked lazily at the first MUL_MAT (side stream, legal inside a relaxed graph capture); a range registry tells all
consumers (Kepler GEMV, GLU, scale+silu epilogue, cuBLAS conversion for prefill, GET_ROWS, get_tensor).
llama-bench full model, K40m + K40c, `-ts 45/55`: **tg128 29.45 -> 34.71**, pp512 146.4 -> 145.5.
test-backend-ops MUL_MAT (128) / GET_ROWS (242) pass on both cards with `GGML_CUDA_KEPLER_Q8R=2`.
Quality (llama-perplexity -c 256 --chunks 4 -ub 1, README text): q8r vs old q8_0 path KLD 0.0106, top-1 97.0 %;
vs upstream mmvq (`GGML_CUDA_KEPLER_GEMV=0`): q8r KLD 0.0614 / top-1 94.1 %, old path 0.0621 / 93.5 % - q8r is no
worse; the ~0.06 gap of all Kepler GEMVs to mmvq on this model is open (mmvq quantizes x to q8_1).
**Bug found on the way:** the q8_0 K-split kernel (hc_*_down_inject) corrupted the state on the full model from the
second perplexity chunk on (PPL 2.63 -> 486 -> nan; `KG_Q8_KS=1`: 2.65 -> 3.17 -> 3.70 -> 4.60); not reproduced by
test-backend-ops, cause unknown -> K split off by default.

### Patches 0030-0031 (2026-12-15)
- **0030** = the xr experiment (q4_K/q5_K MoE GEMV with x in registers), kept opt-in (`KG_XR=1`) because it is slower,
  see below; in the series only so 0031 applies on top.
- **0031**: hyper-connection chain fusion, `KG_HC_FUSE=0` disables, `KG_HC_FUSE_CHECK=1` (graphs off) checks every fused
  call against a reference. 1289 -> ~1130 launches/token.
  - `[SCALE ->] SIGMOID -> SCALE -> HC_POST -> RMS_NORM -> MUL(gamma)` in one kernel. One block per token keeps the 4 stream
    rows in registers and writes only after a barrier: the graph allocator puts the norm output on top of x or the old
    residual in ~95 % of the calls, so a block-per-stream version could fire only 9/222 times. Used for <= 4 tokens only
    (one block per token cost pp512 2 %). Max error vs fp64 host reference ~1e-7 relative, 222/222 calls.
  - q8r `hc_up` MUL_MAT (K = 256) + gated `HC_PRE`: each warp computes the 4 stream gate rows of one embedding index, the
    stream sum is two shuffles, the gate never goes to memory. Max error vs unfused 1e-6 at |x| ~9.
  - tg128 (`-p 512 -n 128 -r 3`, two runs each) **34.68 -> 35.25 (+1.6 %)**, pp512 145.6 -> 145.6.
  - KLD vs unfused 0.0098, top-1 97.0 %. This is rounding noise amplified by the top-8-of-256 routing: changing only
    the q8r reduction order (`KG_Q8R_CFG=3`, no fusion) gives KLD 0.0061 / 98.0 % against the same base.

### MTP speculative decoding (patch 0032, 2026-12-15)
The GGUF carries the MTP head (`qwen4exp.nextn_predict_layers = 1`, `blk.40.nextn.*`), and the fork drafts with it:
`llama-speculative-simple ... -ts 48/52 -c 1024 --spec-type draft-mtp --spec-draft-n-max N --temp 0` (`-ts 45/55` runs
out of memory on the K40c with the draft context). Hash-table prompt, 256 tokens:
| drafts | accepted | t/s (before 0032) |
|---|---|---|
| 1 | 83.6 % | 36.3 |
| 2 | 67.6 % | 32.3 |
| 3 | 43.4 % | 24.3 |
Plain decoding is 35.2, so only one draft token pays. Batch cost (llama-bench pp1..pp4, ms per batch): 31.9 / 42.3 /
55.7 / 75.4. Wall time per MTP step (`LD_PRELOAD` timer around `llama_process`, `CUDA_LAUNCH_BLOCKING=1`): target
verification of 2 tokens ~41 ms, draft catch-up decode 2.8 ms + draft decode 5.0 ms (2.4 of it the lm_head), host 2.6 ms;
1.84 tokens per step.

0032 makes the verification batch take the same fused paths as one token:
- hc_post+norm and hc_up+hc_pre for 2-4 tokens, the hc_down scale+silu epilogue per column;
- q8r GLU (shared expert) for 2-4 columns;
- UNARY*MUL over 3-D strided views (gated GDN output);
- q4_K/q5_K/iq4_xs dense matrices per column (the Q5_K matrices of the MTP head went to mmvq at 2 columns, 3-5x slower);
- a 2-column q6_K lm_head kernel (4.26 -> 3.85 ms; 246 registers, both x halves in registers);
- a 2-column q8r variant with x in registers (attn_qkv_gate 163 -> 152 us; converting each weight once for both
  columns: no gain).

Kernel time added by the second token (event-timed, graphs off): 11.8 -> 8.7 ms per pass; of that the experts are 4.2
(two tokens pick ~16 experts, not avoidable) and q8r 2.6. Batch-2 KLD vs fusion off: 0.008, top-1 98.4 % (noise floor,
see 0031). test-backend-ops MUL_MAT 2911/2911 on the K40c.
**MTP with 1 draft: 36.3 -> 37.1 t/s (plain decoding 35.2, +5.5 %).**
Left: q8r with 2 columns is limited by the uncoalesced x reads (each lane reads its own 128 B); the draft side costs
7.8 ms per step (catch-up and draft could be one decode; a reduced-vocabulary draft lm_head would save ~2 ms); the
Celeron spends ~2.6 ms per step on the host.


### MTP, part 2: host side, draft side, q8r 2-col (2026-12-15)
Same run as above (hash-table prompt, 256 tokens, 1 draft, `-ts 48/52 -c 1024`). Per step (`LD_PRELOAD` timer,
`CUDA_LAUNCH_BLOCKING=1`): target verification 40.3 ms, draft catch-up 2.8 + draft 5.0 ms, host 3 x 0.87 ms; 1.80
tokens per step. Qwen4 here has no partial-rollback cost: `common_context_can_seq_rm` is FULL, so no target checkpoints
are taken or restored (no `llama_state_seq_*` calls at all).
- **`-bs` (backend sampling of the target): 37.1 -> 38.1 t/s**, identical output. The host gaps drop from 0.87 to 0.17
  ms: without it every step copies 2 rows of 248k logits off the K40c (x4 slot) and the Celeron samples them. Draft
  sampling is already on the backend by default (`--no-spec-draft-backend-sampling`: 36.6). **Use `-bs` with MTP.**
- Negative: one draft decode per step instead of catch-up + draft (process() keeps the verification tokens and their
  h rows, draft() decodes the accepted ones in front of id_last; rejected tokens never decoded). Blocking-mode time
  per step -1 ms, but without `-bs` 37.07 -> 36.6 t/s: the eager catch-up runs on the GPU while the host samples the
  target, the merged decode cannot start before sampling. With `-bs` +0.6 % (38.0 -> 38.25), within noise; not kept.
- `KG_MTP_VOCAB=N` (patch 0033, off by default): the draft lm_head scores only vocab rows [0, N), the rest -inf. The
  draft decode goes 4.96 -> 3.11 ms at N = 32768. Acceptance / t/s (with `-bs`):

  | prompt | full | N = 131072 | N = 65536 | N = 32768 |
  |---|---|---|---|---|
  | English | 80.4 % / 38.1 | 80.4 % / 38.9 | 76.7 % / 38.5 | 75.5 % / 38.7 |
  | code | 99.2 % / 42.2 | 99.2 % / 43.0 | 99.2 % / 43.7 | - |
  | Russian | 74.8 % / 36.6 | 53.0 % / 32.8 | 53.6 % / 33.4 | - |

  The low ids are English/code, Cyrillic sits high: a prefix cut is useless for Russian. A frequency-ranked subset
  (gathered rows of output.weight + an id map) would keep it; not built.
- Draft-side kernels (`kprof2.cpp`: kprof tagged per context): the MTP block is all Q5_K (the target layers' hc,
  attention and shared-expert matrices are q8_0), so none of the q8r fusions apply there; the 8-column eh_proj of the
  catch-up falls to mmvq (355 us). Not pursued yet.
- Negative: q8r 2-col kernel with x in registers over 8 rows (`bench/q8r2.cu`). Microbench on the K40c [4096 x 2048]
  71.8 -> 48.8 us, [2048 x 12288] 139.7 -> 123.0, [2048 x 8192] 94.9 -> 85.5 (K40m: 73.7 -> 57.9, 161 -> 155, 110 ->
  106). In the model (A/B, event-timed, per device) attn_qkv_gate 135 -> 144 us on the K40c, ssm_out 74 -> 68, attn_q
  95 -> 105: net zero, MTP 38.0 t/s either way. Not kept; why the microbench does not carry over is open.

**MTP now: 38.1 t/s with `-bs` (plain decoding 35.2, +8 %).**

### Tried on 2026-12-15 without gain (full Qwen4, K40m + K40c, tg128 t/s unless noted)
All measured with `llama-bench -p 0 -n 128` on both sides: tg is ~34.1 there vs ~34.8 when a pp512 test runs first
(same binary, same GPU graph time per device -> host side), so compare within this section only.
- **`-sm tensor`**: 24.5 vs 28.5 for `-sm layer` (measured during a build, relative only). No P2P between the cards
  (`cudaDeviceCanAccessPeer` 0 both ways, topology PHB, K40c behind the PCH x4) -> closed.
- **sm_35+37 build** (K40c reports cc 3.7, 128K regs and 112 KB smem per SM - verified, `bench/sm37.cu`: two 40 KB-smem
  or two 64K-reg blocks are co-resident per SM on the K40c, one on the K40m): tg 34.08 (sm_35 only) vs 33.64. Per-kernel
  test-backend-ops on the K40c within 1 us either way (q5_K MoE down 54.4 -> 57.6 us). The GEMVs are not register-bound.
- **MoE GEMV with x in registers (`KG_XR=1`, branch wip-xr, opt-in)**: correct (KLD 0.00026), faster standalone, but
  tg 34.08 -> 28.86 (sm_35) / 33.64 -> 31.75 (sm_35+37).
- **lm_head on the K40m** (`CUDA_VISIBLE_DEVICES=1,0`, `-ts 55/45` or `50/50`): 34.15 / 34.16 vs 34.08 -> noise.
- **Fewer active experts** (`--override-kv qwen4exp.expert_used_count=int:N`, perplexity -c 256 --chunks 4 vs 8 experts):
  | experts | PPL | KLD | same top-1 |
  |---|---|---|---|
  | 8 | 4.539 | 0 | 100 % |
  | 7 | 4.718 | 0.116 | 93.3 % |
  | 6 | 5.068 | 0.288 | 87.6 % |
  | 4 | 5.984 | 0.652 | 82.9 % |
  -> 7 experts already cost twice the whole Kepler-vs-mmvq gap; not worth any speed.
- **Requantizing the q8_0 dense tensors** (1.77 of ~2.9 GB read per token) to q6_K/q5_K: our K-quant GEMVs run at
  90-130 GB/s vs 170-217 GB/s for q8r, so fewer bytes are slower (us, K40m / K40c, `bench/dense-gemv.txt`):
  | matrix | q8_0 (q8r) | q6_K | q5_K | q4_K |
  |---|---|---|---|---|
  | attn_qkv_gate 2048x12288 | 131 / 115 | 184 / 140 | 143 / 137 | 108 / 105 |
  | attn_q 2048x8192 | 91 / 80 | 127 / 99 | 100 / 96 | 76 / 74 |
  | ssm_out 4096x2048 | 49 / 49 | 70 / 61 | 55 / 57 | 43 / 44 |
  | hc_down 8192x260 | 19 / 22 | 30 / 30 | 34 / 33 | 28 / 28 |
  | shexp 2048x512 | 12 / 13 | 16 / 15 | 16 / 18 | 12 / 16 |

**Why K-quants are slow here** (`bench/opthr.cu`, ops/clk/SM, same on both cards): PRMT ~87, LOP ~85, SHR ~64, FFMA
~168. The q4_K MoE kernel spends per 8 weights 8 PRMT + 2 LOP + 1 SHR (+ ~25 % for scale/min decode) against 8 FFMA,
so integer unpack costs ~3x the math. Next: a K-quant runtime layout that minimises integer ops per weight, at (almost)
the same size - VRAM has ~3 GB left with experts taking 17.5 GB. nvprof metrics do not work on this rig (toolkit 11.8
vs driver 470 -> "Internal profiling error 3959:999", even as root).
- **MoE on two streams** (routed experts || shared expert inside the CUDA graph, branch wip-moe-streams, `KG_MOE_STREAMS=1`):
  regions found and valid in all 40 layers, tg 33.96 -> 33.13. The fork/join in the graph costs more on Kepler than the
  overlap of the two shared-expert kernels (~20 us/layer) saves. Stock `GGML_CUDA_GRAPH_OPT=1` (Q/K/V only) does not match
  this model: 34.08 vs 34.04.
- **gated_delta_net launch bounds** (MINB 2/4/6/8): 36-39 us either way; the kernel is not occupancy-bound (state read+write
  floor 17 us, `bench/gdncopy.cu`).
- **q4_K expert GEMV rewrites** (`bench/moe4k.cu`, K=2048 N=512 x 8 experts, gate was >= +10 % before integrating):
  V3 (current, NW4 RPW2) 32.3 us on the K40c, 42.6 us on the K40m (NW2 RPW4). V5 = precomputed per-lane x sums: 35 vs 31 us
  with the weights L2-resident (the extra loads cost more than the FADDs they save); split accumulators: no change. V6 = one
  warp walks RW rows with double-buffered loads, x and its sums loaded once: best 33.4 us (K40c, 128 regs, no spill);
  on the K40m (64-reg cap from MINB) most configs spill (198-260 us), best 41.4 us (NW2 RPW1 MINB8 RW8) = -3 %.
  Rough issue budget with the measured op rates: ~16 K SM-clocks of work -> 19-22 us at 875-745 MHz; measured 31 us with
  the weights in L2, so the kernel issues at ~65 % of what the op mix allows and neither fewer ops (V5) nor more latency
  hiding (V6) moves it. The rest is likely Kepler dual-issue / register-bank stalls, which CUDA C cannot steer. Stopped here.

## Tensor parallelism on the two K40s (`-sm tensor`, patch 0034, 2026-12-16)
The "closed" `-sm tensor` entry above was wrong about the cause: without P2P the meta backend's AllReduce did not need
P2P at all, it fell back to synchronous host copies because the internal AllReduce (`ggml-cuda/allreduce.cu`: mapped
pinned host buffer, arrival flags spun on inside the kernel) was disabled below Volta only for want of `__nanosleep`.
Patch 0034 enables it on cc >= 3.5 with a plain spin (each flag read is one PCIe round trip anyway), keeps the wire
in F32 pre-Volta and splits the Qwen4 shared expert like dsv4/glm5.

Run: `-sm tensor -ts 50/50` (other ratios do not work: `ffn_down_exps` has K = 512 = 2 q4 blocks, any other ratio
rounds one card's share to 0 and the whole model lands on the other -> OOM).

| (llama-bench -r 3) | tensor 50/50 | layer |
|---|---|---|
| tg128 | **40.71 ± 0.34** | 35.07 |
| pp512 | **193.95** | 144.86 |
| batch of 1 / 2 / 3 tokens, ms | 29.0 / 31.9 / 47.3 | 31.3 / 40.5 / 70.6 |

Steps: stock tensor 27.6 -> internal AllReduce 32.4 (tg32) / ~39.8 (tg128) -> + shared-expert split 40.7.
Max GPU temp 53 C (watchdog on throughout).

- **Accuracy** (`llama-perplexity --kl-divergence`, base = layer split, `-c 256 --chunks 4 -ub 1`, noise floor
  0.005-0.01): F32 wire KLD 0.0051, same top-1 98.4 %; BF16 wire (upstream default) 0.026 / 95.7 % -> F32 default
  pre-Volta, `GGML_CUDA_AR_BF16_THRESHOLD=1` turns BF16 back on. The BF16 wire saved nothing measurable (tensors are 8 KB).
- **End-to-end** (`llama-completion`, 256 tokens, temp 0, sampling included): tensor 40.6-40.8 t/s vs layer
  35.28 with `-bs` / 35.02 without (`-c 2048`; layer `-ts 45/55 -bs` at the
  default context OOMs on CUDA1 by ~1 GB of compute buffer). Backend sampling (`-bs`) is unsupported in tensor mode (`llama_context::set_sampler`) -> CPU sampling,
  ~1.1 ms/token more host time than layer `-bs`, already included in these numbers.
- **MTP in tensor mode**: works, output identical to layer mode, but 39.3 / 38.2 t/s, i.e. no better than plain tensor
  decoding (layer MTP with `-bs`: 37.4-38.0). Per MTP step (`bench/dt2.cpp`, all devices synced after each call):
  target verify of 2 tokens 33 ms (layer 40), draft catch-up 4.5 ms (2.75), draft decode 5.6 ms (4.9), host gaps
  3 x 1.28 ms (3 x 0.17, CPU sampling). The draft head is tiny, so splitting it only adds AllReduces.
  Would need: backend sampling over the vocab-split logits, and the draft head kept on one device.
- **Where the time goes** (`bench/ktl.cpp` timeline tracer + `ktl_an.py`, per device per token): ~21 ms inside the
  ~81 CUDA graphs (one per segment between AllReduces), 80 AllReduces at ~28 us each (2048 floats), ~1.8 ms host gap
  between tokens. ~7-8 ms per device is mirrored work done on both cards (hc ops, router/top-k, norms) - the
  remaining ceiling.

Negative / dead ends:
- Graph splitting is not the cost: `bench/ggap.cu`, 80 graphs vs 1 graph with the same kernels -> 2.2 us/kernel either
  way on Kepler (plain launches: 3.9 us K40m, 6.3 us K40c).
- `GGML_CUDA_AR_POOL_SIZE` 2 -> 16: no change.
- `CUDA_LAUNCH_BLOCKING=1` deadlocks tensor mode (the AR kernels spin waiting for the peer device that is never
  launched) -> profile with event/sync shims instead (`bench/dt2.cpp`, `bench/kprof2.cpp`).
- Merged MTP catch-up decode (layer split): -1.2 % without `-bs`, +0.6 % with -> reverted.
- `-ts` other than 50/50: see above.

Tools: `bench/tp.sh` (llama-bench wrapper, `SM`/`TS`/`P`/`N`/`R`), `bench/mtprun.sh` (MTP run), `bench/dt2.cpp`
(per-call timer), `bench/kprof2.cpp` + `kpname2.py` (per-context kernel profile), `bench/ktl.cpp` + `ktl_an.py`
(graph/kernel timeline).

### Tensor mode, round 2 (2026-12-16)
- **Patch 0035: fusions under `-sm tensor`.** The meta backend had `graph_optimize = nullptr`, so the CUDA backend's node
  reordering for its fusions (ssm_conv_state, GDN prologue, gated norm) never ran in tensor mode: 1465 kernels per token
  per device vs 1255 now (concat + cpy + ssm_conv -> ssm_conv_state etc. in all 30 linear-attention layers). The meta
  backend now hands the graph to the first simple backend's `graph_optimize` (same ops on every device, the device
  subgraphs keep the meta node order); no scratch is offered there (the meta buffer cannot split non-node tensors), so
  the CUDA convert-add scratch pass is skipped. **tg128 40.7 -> 41.5 t/s**, pp512 190-194 (noise), KLD 0.0047.
- **AllReduce cost** (`bench/arbench.cu`, the in-kernel host-memory scheme, two graphs of 200 ARs): flags only 7.7 us,
  2048 floats 21.3 us, ~1.3 us per extra KB -> the K40c's x4 PCH link (write + read of its half) is most of it. Vector width
  8 vs 16 B and 8-16 blocks: no difference. In the model ~28 us/AR, 80 per token = ~2.2 ms/token per device.
- Negative: **F16 wire** (opt-in experiment, `ar-f16-wire.diff` on the rig): KLD 0.025 / top-1 96.1 %, as bad as BF16
  (0.026). The hc residual is sensitive to the rounding of the AR partial sums, F32 stays.
- Negative: **router + top-k** (`bench/router.cu`): the f32 router GEMV [2048 x 256] is at the read floor in any layout
  (12.3-12.8 us, block/row = warp/row), a 256-thread top-8 (12.1 us) is slower than the one-warp kernel (9.3 us, 8 dependent
  rounds = latency-bound), router + top-k fused via last-block-done: 23.8 vs 22.9 us separate. Not integrated.
- Negative: **uneven lm_head split** (`LLAMA_TP_OUTPUT_SPLIT`, `tp-output-split.diff` on the rig). The q6_K lm_head is 1.42x
  slower on the K40m (`q6b-lmhead.cu`, full vocab 3.26 vs 2.30 ms), but giving the K40m 42-45 % of the rows: 40.7-40.9 vs
  39.4-41.0 t/s default -> within noise (expected gain ~0.25 ms/token).
- Profiling under tensor mode: nvprof (CUDA 11.8, driver 470) crashes the app with signal 139 in any mode; kprof events
  include a per-kernel floor of ~5 us (K40m) / ~9 us (K40c) for an empty kernel. `bench/kprof3.cpp` + `kgate.cu` gate each
  timed kernel behind a host-mapped counter so it runs straight from the queue: same numbers as kprof2, i.e. the floor is
  event overhead, not launch lag. Subtract it for small kernels.
- Per token per device now (kprof3, floor-corrected, ~24 ms total at 41.5 t/s): big GEMVs ~11 ms (at the Kepler limit),
  mirrored small ops ~5 ms (hc_down 1.4, hc_pre 1.0, hc_post_rms_norm 0.75, router 0.75, top-k 0.6, shexp gate 0.4),
  per-kernel overhead ~2.8 ms (1255 kernels, overlaps the above), AllReduce ~2.2 ms, host gap ~1.8 ms (CPU sampling on a
  Celeron G1610).
- Hardware note: the rig's CPU root port 00:06.0 (x4) is free; the K40c sits on the PCH x4 (00:1c.0). x8 for the K40c would
  roughly halve the AR time (~+4-5 % tg in tensor mode).
- **Patch 0036: CPU sampling prefilter** (`common/sampling.cpp`, all split modes). Backend sampling is refused under
  `-sm tensor` (vocab-split logits), and the CPU path cost 1.12 ms/token: building all 248K `llama_token_data` (~0.65 ms
  on the Celeron, `/tmp/samp.cpp` microbench) + the chain's first full pass (~0.4 ms). When the chain reaches top-k only
  through samplers that lower a bounded set of logits (penalties, biases <= 0, suppressed tokens) or are disabled (dry,
  top-n-sigma), set_logits now builds only the top_k + n_lowered largest raw logits (one pass, 16-wide block skip +
  min-heap). Grammar / reasoning budget / n_probs / mirostat keep the full set. `LLAMA_SAMPLING_PREFILTER=0` = off.
  Sampling 1.12 -> 0.18 ms/token, byte-identical output (greedy and temp 0.7 + seed). End-to-end, tensor 50/50:
  llama-completion 40.8 -> 42.5 t/s; hash-table prompt plain 42.0 vs **MTP 43.2 t/s** (40.3 before, acceptance 80 %)
  -> MTP pays off in tensor mode now, if only by ~3 %. Layer MTP with `-bs` on the same prompt: 38.0.
- Why not GPU sampling under tensor mode: the meta backend has no all-gather, and an all-gather of the logits would move
  the same ~0.5 MB per card over PCIe as the CPU path; only a two-stage (per-device top-k, then gather 2k candidates)
  scheme would save transfer, for ~0.15 ms/token more. Not worth it after 0036.
- **Patch 0037: deferred MTP catch-up (one draft decode per step).** Host-side timing (temporary instrumentation of
  `process_ubatch` / `ggml_backend_sched_alloc_graph`): the draft context rebuilt its graph on all 288 calls of a
  258-token run, because catch-up (2 tokens) and draft (1 token) alternate and llama reuses only the last graph:
  build 0.17 + alloc 1.07 ms (`alloc_splits` 0.94 ms for 164 nodes: gallocr re-plans) + 1.6 ms graph_compute host time
  under tensor mode (meta subgraph rebuild on every new graph uid) per call. The target graph costs 3.6 ms build +
  49 ms alloc under tensor mode (6741 nodes, layer: 5.5 ms) - rare, but `LLAMA_GRAPH_REUSE_DISABLE=1` shows it:
  verify 48.6 -> 83 ms/call. The deferred catch-up from 2026-12-15 (then -1.2 % / +0.6 % in layer mode, not kept) now
  pays: draft builds 288 -> 41, **tensor MTP EN 43.3 -> 46.6 t/s, RU 43.4 -> 46.0 t/s**, byte-identical output; layer
  `-bs` 37.9 -> 38.1. `KG_MTP_MERGE=0` = old behaviour.
- MTP `--spec-draft-n-max 2` / 3 under tensor mode: 34.7 / 27.1 t/s (acceptance 61 / 46 %): verification of 3-4 tokens
  is too expensive on Kepler (more experts per layer), n-max 1 stays best.
- Negative: Kepler q4_K/q5_K GEMV for up to 8 columns (the 8-column eh_proj of the catch-up runs on mmvq, 354-484 us in
  the kprof3 profile): 43.1-43.3 t/s either way, not on the critical path.
- Device balance under tensor MTP (kprof3, graphs on): the K40m spends 13 % more time in graphs than the K40c (mostly the
  q6_K lm_head, 1.42x slower there), the K40c waits at each AllReduce.

- Uneven lm_head split re-tested under MTP (patch 0037, `LLAMA_TP_OUTPUT_SPLIT` from tp-output-split.diff): 0.50 -> 46.37/46.45 t/s, 0.44 -> 46.53/46.53, 0.40 -> 46.14. +0.2-0.3% = noise, not integrated.

- **Patch 0038: llama-server fix for 0037.** The server trims the slot memory to the reused prompt prefix before the
  next request; the deferred catch-up rows of the previous request were then decoded at their old positions and the
  new prompt batch failed the M-RoPE position check (`X = 296 < Y = 13`): every second request errored. Deferred rows
  are now dropped unless they continue the draft KV. CLI output byte-identical. `bench/srvtest.sh` (3 rounds x EN/RU/code,
  256 tok, temp 0, `-c 4096 -np 1`), tensor 50/50:

  | | EN | RU | code |
  |---|---|---|---|
  | plain | 42.0-43.0 | 41.8-43.0 | 42.1-42.9 |
  | MTP n-max 1 | 44.5-46.3 (77.6 %) | 45.2-46.1 (76.4 %) | 47.1-48.3 (82.1 %) |

  Acceptance is identical across rounds (no collapse on later requests, unlike the old `-bs` + MTP case). First
  request of a server run is ~2 t/s slower (warm-up).
- Negative: `KG_MTP_VOCAB` (prefix-cut draft lm_head) aborts under `-sm tensor` (`ggml-backend-meta.cpp:612
  GGML_ASSERT(concat_axis != src_ss[0].axis)`: the -inf padding is concatenated along the split vocab axis). Not fixed:
  in layer mode it cost ~5 points of EN acceptance and broke RU, ceiling ~2 %.

- **Patch 0039: q8r launch config by shape for 3-4 columns.** Forward pass of 1/2/3/4 tokens (tensor 50/50,
  llama-bench pp1..4) was 27.6 / 31.4 / **46.2 / 63.7** ms: the 3rd token cost 4x the 2nd. kprof3 diff 2 vs 3 tokens:
  dense q8r GEMV 8.7 -> 18.5 ms per pass per card (attn_qkv_gate half 91 -> 228 us). Not the I2F: converting each
  weight once for all columns (as the 2-column path does) changed nothing (228 -> 234 us), with old configs 4 columns got
  worse (63.7 -> 73), reverted. Cause: every block re-reads x for all columns (NC x 8 KB at K = 2048); with 2-row blocks
  that is ~6x the weight bytes at NC = 3, L2-bound. Per shape and config (us, K40m / K40c, NC = 3):

  | rows (K) | 2-row blk | 4-row blk | 8-row blk |
  |---|---|---|---|
  | 6144 (2048) | 235 / 242 | 175 / 172 | **146 / 109** |
  | 4096 | 159 / 165 | 120 / 119 | **108 / 86** |
  | 2048 | 80 / 85 | **63** / 64 | 64 / **56** |
  | 260 (8192, hc_down) | 54 / 55 | **45 / 47** | 55 / 57 |
  | 32 | **11 / 16** | 13 / 17 | 19 / 24 |

  Default for NC > 2 now: >= 1024 rows 8-row blocks, >= 128 rows 4-row, else 2-row. **Passes 3 / 4 tokens 46.2 -> 42.7,
  63.7 -> 55.8 ms**, 1-2 tokens unchanged. MTP n-max 2: 34.7 -> 36.8 t/s (acceptance 61 %), still below n-max 1 (46.4):
  a step costs ~60 ms (verify 42.7 + two chained draft decodes ~15 ms with graph rebuilds + host) for 2.2 tokens.
  n-max 2 would need verify ~35 ms AND draft ~9 ms. Helps multi-slot decoding (2-4 requests in parallel) as is.

### 0040 hc_post_rms_norm split per HC stream
- `dsv4_hc_post_rms_norm_f32` ran as one 512-thread block per token (12-16 us, 80x per token per card). Split: one block
  per (token, stream) when dst / mul / x do not overlap (exact in-place aliasing with the residual allowed). In ~2/3 of
  the calls xn (mul output) overlaps x, which every stream block reads = real cross-block race -> original kernel there.
- tg128 tensor 50/50: 40.98 / 41.05 -> 41.42 / 41.46 t/s (+1 %), CLI MTP output byte-identical. Server MTP after 0040:
  EN 44.9-46.6, RU 45.7-46.5, code 47.6-48.7 t/s.

### Negative: MTP + ngram-mod hybrid (`--spec-type draft-mtp,ngram-mod`)
- Defaults (n-min 48 / n-max 64) abort: cudaGraphInstantiate out of memory on the wide verify batch.
- n-match 8, n-min 2, n-max 3: first round EN 44.8 (like MTP), RU 29.5, code 39.7; rounds 2-3 (prompts repeat, so the
  n-gram cache hits, 184 of 194 drafted tokens accepted) **25.5-28.4 t/s**. Even near-perfect drafts lose: 3-4 token
  verify passes cost 42.7 / 55.8 ms vs 27.5 for one. Same wall as MTP n-max 2; revisit after the wide-verify work.

### Negative: exact pruned lm_head (sketch + Cauchy-Schwarz bound, idea from seppia)
- Study on the real q6_K lm_head (248320 x 2048) and 363 real lm_head inputs (EN / RU / code generations), CPU tool
  `bench/prune_study.cpp`: rows mean-centred, residual quantized to b bits per row, bound |e.x| <= |e| |x|.
- |x| ~ 94.5 while the logit spread is small (top-1 12-27, top-40 6-14, median ~ -1). Mean relative residual norm
  per b = 0/1/2/3/4 bits: 0.72 / 0.44 / 0.26 / 0.15 / 0.08 -> radius ~42 / 24 / 14 / 7.8 logits at 1/2/3/4 bits.
  Survivors with the bound (threshold = K-th lower bound): K=1 at 4 bits median 41.7k of 248k, K=40 ~all rows.
  An exact pruned head does not work for this model.
- Approximate variant works: the true argmax was inside the top-16 of a 1-bit sketch for 48/48 inputs (top-10 inside
  top-1024: 99.6 %, top-40 inside top-1024: 97 %; 2-bit: top-40 inside top-256 99.7 %). Usable where exactness is not
  needed: the MTP draft argmax (a wrong draft only costs acceptance). See PLAN.

### Negative (for now): DFlash2 drafter (`foobarbif/Qwen4-35B-A3B-DFlash2-GGUF`, Q8_0, 411 MiB)
- `-sm tensor`: aborts at init, `ggml-backend-meta.cpp:587 GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0)`
  (target-feature extraction under the meta backend).
- `-sm layer`, drafter on the K40c (`-devd CUDA1 -ngld 99`), srvtest 3 rounds x EN/RU/code, temp 0, 256 tokens:
  plain 35.6, MTP n-max 1 37.1-38.4 (147 drafted / 108 accepted), **DFlash2 n-max 2 26.9-28.3** (267 / 121 = 45 %,
  ~1.91 tokens per round), **n-max 3 21.0-23.4** (366 / 132 = 36 %, ~2.1 per round).
- Acceptance is low on this abliterated target (drafter trained on the base model): +0.17 tokens per round over MTP
  for a 3-token verify (42.7 vs 31.4 ms in tensor mode). Break-even with MTP would need a 3-token pass <= ~33 ms and a
  free draft; not worth fixing the tensor-mode assert before the wide-verify work.

### 0041 1-bit sketch lm_head for the MTP draft (`KG_MTP_SKETCH=1`)
- Draft head only needs its argmax. q6_K lm_head rows -> sign bits of the mean-centred row + mean |c| (~32 MB per
  card, built at the first draft call); score via a nibble table of x in shared memory, best row per thread, best 16
  per block, exact q6_K rescore of the 240 candidates, -inf elsewhere. Microbench `bench/sketch.cu` on the real
  lm_head + 363 real inputs: global argmax kept for 360/363; score 380-390 us per half vocabulary (first version with
  256-thread blocks 440-650 us: one 34 KB table per SM = 8 warps), rescore 30 us.
- kprof: kgs_score 363-371 us + kgs_rescore 29-33 us per draft step per card instead of q6_K 1.3-1.6 ms.
- CLI MTP tensor 50/50: 46.8 / 46.9 -> 47.9 / 47.9 t/s, output byte-identical, acceptance unchanged (80.4 %).
  Server (srvtest): EN 44.9-47.1, RU 46.8-47.8, code 48.5-49.7 t/s (before EN 44.9-46.6, RU 45.7-46.5, code 47.6-48.7).
- Side finding: the verify pass lm_head with 2 columns (q6_K_st2) costs 2.8 ms on the K40m and 1.95 ms on the K40c.

### 0042 gated ssm_norm folded into the GDN kernel (`KG_GDN_TAIL=0` disables)
- Decode graph after each GDN: RMS_NORM -> MUL(ssm_norm) and SIGMOID(z) -> MUL, two kernels per linear-attention layer
  (rms_norm+mul, unary_mul fused upstream). The GDN grid is 16 heads x 8 CTAs (16 columns each), so the norm over a
  head row needs all 8: each CTA bumps a per-head counter after its stores (threadfence), the last one norms the
  head rows (one warp per token, float4 per lane, same sum order as rms_norm) and resets the counter. Only on the
  prologue path (decode / verify, S_v 128). -60 kernels per token.
- The allocator puts the MUL output in place on the GDN output, so an exact in-place alias is allowed (each row is read
  and written by the same lanes); the z views stay outside the fused group (their source is not in it).
- llama-bench tg128 tensor 50/50: 41.27 / 41.47 -> 41.71 / 41.83 t/s (+1.0 %). CLI MTP: 47.82-47.95 -> 47.90-48.10
  (+0.3 %, verify passes are 2 tokens, the tail CTA is serial). Output byte-identical (MTP run, 258 tokens).
- AllReduce, re-read before this: arbench says the flag round trip is 7.7 us and the rest of ~28 us is the K40c reading
  over its x4 PCH link; no software lever left before the slot move (`research/2026-12-16-desk-research.md` C for after it).

### Max context (server, tensor 50/50, MTP n-max 1, f16 KV, `bench/ctxtry.sh`)
- `-c 65536`: loads, first request dies with CUBLAS_STATUS_ALLOC_FAILED. `-c 57344`: loads (12166 of 12206 MiB per card),
  short request fine, a 40k-token prompt OOMs in prefill. **`-c 49152`: 40323-token prompt OK** (12153 MiB per card),
  pp 134.6 t/s at that length (~5 min to the first token), tg 39.8 t/s at 40k depth, answer correct.
- `-c 32768` (the owner server) keeps ~0.5 GB per card free. `llama_params_fit` is not implemented for tensor split,
  so there is no automatic fit: an oversized `-c` fails at runtime, not at load.

### Verify-pass expert overlap (`research/2026-12-16-desk-research.md` A; temporary `KG_DUMP_IDS` dump, device 0, graphs off, `bench/kgi_an.py`)
- MTP n-max 1 verify passes carry 2 tokens -> 16 (expert, token) channels per MoE layer. Measured union of the two
  tokens' top-8 over all 41 MoE layers (incl. the MTP layer 40), 256-token answers:
  EN 12.65, RU 11.70, code 13.02 of 16 -> 3.0-4.3 experts shared (19-27 % of the expert weight decodes are repeats).
  Per layer 9.6 (RU, layers 34-36) to 15.1 (layer 0). Uniform independent routing would share ~0.25.
- So a channel per unique expert with both token columns (one unpack, two FMAs) saves ~20 % of the expert decode work
  in every verify pass; the q6_K/q8r 2-column kernels show the unpack is the Kepler cost. Next: PLAN item.

### 0043 MoE GEMV up to 256 tokens (`KG_ID_GEMV_MAX`, default 256; was a fixed 8)
- Found via the prefix-cache check (RESEARCH E): the server reuses a 5.8k-token prefix across turns under tensor + MTP
  (cache_n 5820, only ~40 new tokens processed), but those 40 tokens took 2.0 s. llama-bench: pp8 76 t/s, pp16 27,
  pp40 44, pp128 99, pp512 195 -> ~0.55 s fixed per ubatch once a batch has > 8 tokens.
- kprof3 pp16: `kepler_mmid_gemm` 3.4-3.7 ms per call on the K40m (1.2-1.5 ms on the K40c), ~410 ms per ubatch;
  the K40c waits in the AllReduce. Each used expert (~100 of 256 at 16 tokens) is dequantised into a 64-column tile
  that holds 1-2 tokens. The decode GEMV (channel per token and slot) streams the same experts ~10x cheaper there.
- pp (t/s) threshold 8 -> 256: pp16 27 -> 70, pp40 45 -> 111, pp64 67 -> 140, pp128 98 -> 157, pp256 140 -> 184,
  pp512 196 -> 193 (mmid kept above 256). PPL -c 256 x4 chunks: 4.606 (mmid) vs 4.574 (GEMV), within +/-0.68.
- Side finding: the K40c reports compute capability **3.7** (GK210: 2x registers, 112 KB smem per SM), the K40m 3.5 -
  the likely cause of the 1.2-2.5x per-kernel gap between the cards on register/smem-heavy kernels.

### Slot swap test (2026-12-16 evening; Celeron G1610, ASUS P8B WS)
- Before: K40m on CPU 00:01.0 (x16), K40c on PCH 00:1c.0 (x4). Tried: K40c on 00:01.0 (x16), K40m on CPU 00:06.0 (x4),
  both gen2 max. Fan layout allows only these positions (the K40c's blower needs the room); x8/x8 is not possible.
- Result (patches up to 0043): tg128 42.0 (41.8 before, same), **pp512 178 (194-196 before, -9 %)**, CLI MTP 47.05 / 47.13
  (~48.0 before, -2 %). Device order (CUDA_VISIBLE_DEVICES=1,0) changes nothing. Likely cause: the slower card (K40m)
  now also has the slower link, so its AllReduce reads add to the critical path; before, the faster K40c absorbed its
  x4 link while waiting for the K40m. -> the old layout is better.
- **Layout 2 (kept): K40m on CPU 00:01.0 (x16), K40c on CPU 00:06.0 (x4)** - both on CPU lanes, the PCH slot empty:
  tg128 **43.65** (41.8 old layout, +4.4 %), pp512 194.8 (same), CLI MTP **49.3 / 49.5** (~48.0, +3 %). The K40c's
  reads no longer cross the DMI. x8/x8 (black + blue slots) is the only layout left untested (cooling).
- P2P: still CNS (driver: chipset not supported); IOMMU is already off (no VT-d on the G1610, 0 iommu groups), so
  iommu=pt / ACS settings cannot change it.

### Negative: verify-pass expert dedup (RESEARCH A; `bench/moe-dedup.diff`, env `KG_MOE_DEDUP=1`)
- Channel mapping on the device (`kg_channel_dd`): a token-0 channel whose expert token 1 also uses computes both
  columns, token 1's duplicate channel exits. q4_K/q5_K (G = 4 and G = 1, GLU) and iq4_xs (GLU and plain) kernels got a
  2-column body (generic lambda, `if constexpr`); output byte-identical to the 1-column path.
- v1, 2 columns over the warp's R rows: the DD instantiations spill 8-416 B/thread under the existing launch bounds
  (cfg 7 on the K40m: 96 regs) -> CLI MTP 47.4-47.6 vs 49.3-49.5 t/s.
- v2, 2 columns in two passes of R/2 rows (no spills except q5_K cfg 7, 104 B): 47.7-47.9 vs 49.2-49.4 t/s (-3 %).
  Each pass loads x for both columns, so x traffic through the texture path doubles per pass; the same wall as the
  earlier multi-column q4_K/q5_K GEMV negative. The saving (~20 % of the expert weight decodes in verify passes only)
  does not cover it. Would need x in shared memory per channel (KM-style staging) - not pursued.

### 0044 kepler_mmid_gemm without smem padding: 3 blocks per SM on the K40m (prefill +27 %)
- pp512 kprof3 (RESEARCH D): `kepler_mmid_gemm` (grouped MoE GEMM, batches > 256 tokens since 0043) is ~1.24 s of a
  ~2.7 s pp512 on the K40m vs ~0.54 s on the K40c (cc 3.7, 112 KB smem per SM). Tile As/Bs [32][64+4] floats = 17408 B:
  on cc 3.5 (48 KB) only 2 blocks per SM fit. The +4 padding is not needed (stores are consecutive per warp, reads are
  float4 broadcasts) -> 16384 B, 3 blocks per SM. Registers unchanged (106-133), arithmetic unchanged (PPL on the mmid
  path 4.6059 = before, to the digit).
- **pp512 195 -> 249 t/s (+27 %), pp1024 260.** Decode untouched (mmid only runs above 256 tokens).

### Negative: ptxas 10.2 instead of 11.8 (RESEARCH I; `bench/ptxas-wrap.sh`)
- CUDA 10.2 toolkit extracted to `/opt/llm/cuda-10.2` (runfile `--noexec --target`, no driver, nothing installed system-wide).
  nvcc 10.2 itself cannot be used: it rejects gcc 11, and with the check bypassed glibc 2.35 headers fail to parse.
- `/opt/llm/cuda-mix` = 11.8 toolkit with `bin/ptxas` replaced by a wrapper: it rewrites `.version` in the 11.8 PTX to 6.5
  and runs ptxas 10.2 (`KG_PTXAS_LOG` logs every call). Configure with `-DCMAKE_CUDA_COMPILER=/opt/llm/cuda-mix/bin/nvcc
  -DCUDAToolkit_ROOT=/opt/llm/cuda-11.8` (without the root FindCUDAToolkit fails on the symlinked layout). The executables
  then fail to link (libcudart not found via rpath-link); not needed: the A/B swaps only `libggml-cuda.so` into a copy of
  build-rig/bin (same source, LD_LIBRARY_PATH beats RUNPATH, checked with ldd + md5).
- cuobjdump over all 9774 kernels: ptxas 10.2 uses more registers in 2737, fewer in 873, more stack in 763. Hot Kepler
  kernels (GEMV, mmid, GDN): +-1-5 registers, no spills either way.
- llama-bench tensor 50/50, alternating x2: tg128 43.65 / 43.63 (11.8) vs **43.12 / 43.14 (10.2, -1.2 %)**, pp512 253.4 / 252.6
  vs 251.7 / 250.5 (noise). The "CUDA 11 is slower on Kepler" reports do not hold for these kernels; 11.8 stays.

### Negative: AllReduce without PCIe reads (RESEARCH C; `bench/regtest.cu`, `bench/arrelay.cu`)
- After layout 2, `arbench`: 2048 floats **18.3 us** (21.3 before), flags only 6.0 us (7.7). The K40c's reads no longer cross
  the DMI; the rest is still its x4 link.
- GDRCopy 2.7 (built in `/opt/llm/gdrcopy`, `gdrdrv` loaded by hand with insmod, unloaded after) works with driver 470 on
  both K40s: CPU writes into GPU memory through BAR1 at 4.7 GB/s, reads ~100 MB/s.
- GPU -> peer GPU writes around the P2P whitelist (map the peer's BAR1, `cudaHostRegister(..., IoMemory)`, let kernels store
  into it): refused. As a user "operation not permitted", as root "invalid argument", for the gdrdrv mapping and for the
  sysfs `resource1` / `resource1_wc` mappings of either GPU. Driver 470 does not register NVIDIA BARs as IO memory, so
  there is no P2P path without a patched driver.
- CPU relay (GPU writes partial + flag to pinned host memory, one spinning host thread copies it with WC stores into the
  peer's memory via gdrdrv, the peer polls local memory), same in-kernel loop for both schemes, us per AR:
  n=0 3.09 -> 2.18, 512 7.17 -> 5.82, **2048 16.25 -> 17.79**, 4096 28.31 -> 26.51. At our size the relay loses: the same
  8 KB still cross the K40c's x4 link (now as CPU writes), and one thread serialises both directions. Two relay threads
  might win a few us, but the Celeron G1610 has 2 cores and no HT, so there is no core to spin on in production. Dropped.
- Side number: the in-kernel loop is ~2 us per AR cheaper than arbench's graph of AR kernels (16.25 vs 18.3) -> the
  kernel boundary around each AR is worth ~0.15 ms/token; that is the persistent-segment-kernel idea (PLAN Stage 4).

### SASS control words (PLAN Stage 4 entry, RESEARCH I/J; `bench/sass/`): tooling works, no end-to-end gain
- **J, integer rates re-measured** (`opthr3.cu`, inline PTX so nothing folds, SASS checked): LOP / IADD / PRMT ~93 (K40m) /
  ~97 (K40c) ops/clk/SM = ~3 warp-instructions per clock, FFMA ~153. The guide's 160 for LOP/IADD is not reached with
  ptxas's code. The old opthr.cu numbers stand; its LOP figure was not a folding artefact.
- **KeplerAs** (PPoPP'17 artifact, `/opt/llm/kepleras`, Perl): `-t` on our cubins fails mostly on Maxwell reuse-flag checks
  (meaningless on Kepler); real encoding bugs fixed in the grammar (`kepleras-grammar.diff`): LOP32I bool bits (0x01/0x02
  << 56, not 0x0020/0x0040 << 48), ISUB with a constant first operand. Then extract -> insert round-trips opthr3.cubin
  byte-identically. On the production GEMV cubin it still mis-encodes IADD32I.CC, TEXDEPBAR, LDG.E.T/.128.T, predicated
  EXIT, I2I - so for real kernels a ctrl-only patcher (`ctrlpatch.py`) edits the 7 control bytes per 64-byte bundle in
  the ELF and never re-encodes instructions.
- **Control-word meaning, empirically**: ptxas marks dual issue with 0x04 on the first slot of a pair, singles are
  0x20 + stall. Same instructions, only ctrl rewritten (checksums identical in every variant):
  all singles, no stall: LOP 93 -> 109 / 97 -> 120, but FFMA 153 -> 114.
  **un-pair only int+int dual issues, keep the rest** (`ctrlpatch.py` rule): LOP 102 / 124, PRMT 102 / 124, FFMA 148,
  2 LOP + 2 FFMA 116 -> **142**, 2 PRMT + 2 FFMA 116 -> **142**, 1 LOP + 3 FFMA 129 / 149 -> **165**.
  So ptxas's int+int pairing costs up to ~25 % on unpack-like synthetic loops.
- **Production**: the GEMV/mmid cubin (#38 of 171, 184 kernels) sits verbatim in libggml-cuda.so -> patched copy spliced
  in (`splice.py`, same length), 15453 int+int pairs split. llama-bench alternating x2: tg128 43.64 / 43.68 vs **43.62 /
  43.73**, pp512 252.8 / 252.7 vs 251.6 / 251.7 -> no change. `moe4k` microbench patched the same way: V3 DRAM
  40.9 -> 39.7 us, V3 L2-resident 38.3 -> 36.8, but V2 / xreg variants +2-3 % slower; i.e. +-3 % per kernel.
  The q45_K kernels do have ~1/3 of their dual pairs int+int (`ctrlstat.py`), but they are bound by load latency and the
  IMAD / FADD / load mix, not by int+int issue. Same picture as the ptxas 10.2 A/B.
- Status: the cheap SASS lever (scheduling bits) is spent. What is left is real SASS rewriting (instruction order,
  register allocation, load batching) of one kernel by hand; given +-3 % from ctrl bits and a memory-bound decode, the
  expected gain is below the PLAN's +2-4 %. Kept as tooling, not pursued further now.

### Patch 0045: MoE tail folded into the shared-expert gate kernel (2026-12-16)
- What: `moe_weighted_reduction` (sum of 8 scaled expert rows) used to run as its own kernel, then the shexp gate
  (1-row GEMV -> sigmoid -> mul -> add) as `k_shexp_gate`. Now the reduction node is deferred at eval time and
  `k_moe_shexp_tail` does both at the gate MUL_MAT. Same summation order -> bit-identical output.
- First try reordered the graph (moved the reduction next to the gate): broke the meta backend's delayed-AllReduce
  placement (it expects the moe chain right after the down GEMV; the AR landed before the tail). Reworked to no
  reordering: defer at eval, extra alloc deps (`add_alloc_dep(experts|weights|scale, add)`) keep the inputs alive.
  `graph_optimize` runs before allocation, so the overlap check there must not touch buffers (segfault otherwise).
- kprof3: 22120 -> 21400 launches per 18 tokens = -40 kernels per token per device.
- A/B (`KG_MOE_TAIL=0/1`, alternating, 2x each): MTP 49.51 -> 49.71 t/s (output byte-identical, accept 82.27 % both),
  llama-bench tg128 43.64 -> 44.00 (+0.8 %), pp512 252.7 -> 250.8 (within the +-4 noise).

### Patch 0046: deferred AllReduce, fused with hc_post + rms_norm (2026-12-16)
- What: after each of the 80 ARs per token the next subgraph starts with `[SCALE ->] SIGMOID -> SCALE -> HC_POST(x) ->
  RMS_NORM -> MUL`. The comm call now only records small F32 ARs (<= 64 KB, kernel path) per device; the device's next
  graph_compute launches it at its first compute node, as one kernel with the hc_post + norm when that node matches
  (one block per token: stage my row, wait for the peer, x = mine + peer, then the unchanged hc_post + norm math).
  -80 launches per token per card, the AR moves into the CUDA graph (fewer host launches on the Celeron).
- Design points: token and staging slot in device memory (a graph replay must not bake host arguments in); every
  kernel signals all 8 arrival flags and waits on all 8 of the peer's, so a fused kernel on one card can pair with the
  plain one on the other; a graph captured with an AR pending is replayed only while one is pending (else recaptured).
- **Deadlock found on the way** (llama-bench fine, MTP run hung with one card at 100 %): the card whose AR is launched
  spins until the peer's AR runs, and the peer's is only launched when the host reaches the peer's subgraph. Any
  host-blocking call in between (pool cudaFree / cudaMalloc during warm-up, syncs) deadlocks. Rule now: flush all pending
  ARs before blocking calls, and flush the peers' whenever a device takes its own outside a pure graph replay (direct
  eval or capture). In steady state both cards replay, so both stay fused.
- kprof3 cannot profile it (its per-launch gate kernels hang with the deferred AR); verified by A/B instead.
- A/B (`KG_AR_DEFER=0/1`, alternating, 2x): CLI MTP 49.53 / 49.57 -> 49.99 / 50.12 t/s (**first time > 50**), output
  byte-identical, accept 82.27 % both; llama-bench tg128 43.95 / 43.22 -> 44.31 / 44.48, pp512 unchanged (~250).
  Fusion share (`KG_AR_FUSE=0/1` with defer on, alternating, 2x): 42.38 / 42.49 -> 42.81 / 43.25.
- Noise note: the rig has 3.8 GB RAM and `per_layer_token_embd` stays on the CPU, read from the mmap of the 33 GB file;
  tg absolute values move with the page cache (the fusion pair above ran after profiling runs: ~1.5 t/s lower for
  both sides). Only alternating A/Bs within one session are comparable.

### Patch 0047: MoE tail as the shared-expert down GEMV epilogue - opt-in, mixed (2026-12-16)
- What: removes 0045's `k_moe_shexp_tail` launch (40 per token). The gate g = sigmoid(w . x) needs all of x, too costly
  in each of the 128 q8r_narrow blocks, so the shared-expert gate/up GLU launch (same x, runs earlier) gets one extra
  block that computes it, emulating k_shexp_gate's 256-thread reduction order with its 2 warps; the q8r_narrow down
  GEMV then writes `sum_e experts*scale*weight + down*g` into the ADD directly. Output byte-identical.
- A/B (`KG_MOE_TAIL_EPI=0/1`, alternating, 2x): llama-bench tg128 44.41 / 44.66 -> **45.12 / 44.90 (+1.1 %)**, but
  CLI MTP 49.02 / 49.03 -> 48.40 / 48.37 (**-1.3 %**). First version (serial loads in the gate block): MTP -2.0 %, tg
  +0.5 %; batching the loads (8 strides and both tokens in flight) fixed tg, not MTP. One token only (verify keeps
  0045): MTP 49.27 -> 48.99 (one pair, -0.6 %).
- Why MTP loses (not profiled; kprof3 cannot run with 0046): the extra block makes the GLU kernel end later (its 2048-long
  dot is a latency chain of ~8 L2 round trips per virtual warp, 4 virtual warps per real warp), and the per-row expert
  sum runs on 1 lane of 8 in q8r_narrow; at 1-2 tokens per launch that is about what the saved launch was worth.
- Kept **off by default** (MTP is the mode in use); `KG_MOE_TAIL_EPI=1` for plain decode. Better variant to try:
  compute g in the router GEMV (same x, F32 weights, 256 rows already) as a 257th row - needs a different reduction
  order, so no byte-identity, KLD check instead.

### MTP head: unsloth Dec-7 head grafted in, and the stock reference (2026-12-17) - negative for n-max 1
- What: the unsloth repo's standalone `MTP/mtp-Qwen4-35B-A3B-Q5_K.gguf` (Dec-7 "updated official MTP") has the same 30
  `blk.40.*` tensors as our Mix (names, Q5_K/F32/BF16 types, shapes); all 30 differ byte-wise from ours (even the F32
  norms), so our file has the earlier head. `bench/graft40.py put` overwrote them in place in a copy
  (`Qwen4-35B-A3B-abliterated-Mix-33G-mtp1207.gguf`, `graft40.py cmp` = 0 differ). The stock UD-IQ4_XS shard 1's
  built-in head is byte-identical to the standalone Q5_K head. unsloth's own claim (B200, 3 drafts): draft acceptance
  0.87/0.49/0.16 -> 0.85/0.68/0.54, i.e. the gain is in drafts 2-3.
- A/B (`llama-server`, `bench/srvtest.sh`, 3 prompts EN / RU / code x 3 rounds, 256 tokens, greedy, `KG_MTP_SKETCH=1`,
  two passes in alternating order, pass b reproduced pass a token for token). Accepted / drafted, tg rounds 2-3:

  | n-max | old head (ours) | Dec-7 head |
  |---|---|---|
  | 1 | 107/148, 111/143, 112/143 (72-78 %); 47.8 / 48.5 / 49.3 | 107/148, 110/144, 109/146 (72-76 %); 47.9 / 48.1 / 48.5 |
  | 2 | 138/232, 137/235, 137/235 (58-59 %); 39.0 / 38.7 / 38.7 | 143/223, 138/232, 142/225 (59-64 %); 40.6 / 39.1 / 40.2 |
  | 3 | 145/326, 142/334, 149/318 (43-47 %); 30.8 / 30.3 / 32.6 | 158/290, 152/304, 156/297 (50-54 %); 34.8 / 32.8 / 34.8 |

- The new head helps deeper drafts (n-max 3 +13 %, n-max 2 +3-4 %), but n-max 1 - our mode, because a verify of n+1
  tokens touches the union of their experts - gets nothing (EN equal, RU/code -1 to -3 accepted, tg -0..-1.6 %).
  n-max 2 with the new head is still ~1.2x slower per token than n-max 1 (40 vs 48). **Default stays the original
  head.** The grafted file is kept for the wide-verify work.
- Stock reference, same head (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, not abliterated): n-max 1 112/143,
  104/150, 111/143 (69-78 %), n-max 2 148/212, 136/237, 142/223 (57-70 %) - same range as our Mix, so the
  abliteration does not cost acceptance; our draft-1 acceptance on these prompts is simply ~0.75, not 0.85-0.89.
  Speed: llama-bench tg128 **27.5** (Mix 44.5-44.7), pp512 **266** (Mix 252); server plain 27.8, MTP n-max 1 30.3-32.3.
  Its experts are IQ4_XS (gate/up) + Q4_K (down), which miss the Kepler GEMV fast paths our Mix was requantised for;
  pp is 5 % higher than ours (the IQ4_XS gate/up mmq path, worth a look for prefill).

### --lazy-mode and the n-gram table's disk reads (2026-12-17)
- `--lazy-mode on` changes nothing for this model: qwen4exp flags only `per_layer_token_embd` with TENSOR_READ_LAZY,
  and the default `auto` already makes every flagged tensor > 4 GiB lazy (ours is 10.7 GiB): rows are read from the
  mmap on demand (MADV_RANDOM), never resident in full. `-ot per_layer_token_embd=CPU` is redundant but harmless.
- Disk cost measured in llama-server (MTP n-max 1, 5 prompts EN/RU/code/history x 512 tokens, then the same 5 again;
  /proc/pid majflt + io read_bytes): new text **3-7 major faults / ~0.08 MB read per token**, RSS grows ~250 MB per
  512 tokens (2.7 GB after 2.5k tokens); the repeat pass has 0 faults and is only **~1.6 % faster** (47.5 -> 48.2,
  50.2 -> 51.4, 45.0 -> 46.0). So the n-gram table on disk costs <= ~2 % on a cold page cache: a VRAM / RAM hot-row
  cache is not worth building; the +-1.5 t/s bench noise is this page-cache state.

### Long-context decode: profile, and patch 0048 one-block top-k (2026-12-17)
- llama-bench tg64 by depth (MTP off): d0 40.8, d1024 41.7, d2048 41.1, d4096 40.1, **d8192 36.9, d16384 37.1** -
  flat to 4k, a step at 8k, flat again (QSA: the indexer keeps 512 pooled blocks of 4 + a 64-cell tail, so attention
  reads at most ~2.1k cells at any depth; `flash_attn_ext_rows` reads only the listed rows).
- kprof3 (KG_AR_DEFER=0, n=48 minus n=16 runs = 32 decode tokens, d0 vs d8192), per token per device: +7.1 ms K40m /
  +4.4 ms K40c, of which **CUB radix sort 60 launches = ~2.2 ms per device** (the indexer's top-k), flash_attn_tile
  rows kernel 10 x 97 us (K40m, grid 15) / 69 us (K40c, grid 30) vs 23 us at d0, the rest AR wait.
- Why the sort: the indexer's decode top-k is one row of n_pool + 64 columns (2112 at 8k) with k = 512. Without CUB
  DeviceTopK (CCCL < 3.4.3 on CUDA 11.8) `ggml_cuda_op_top_k` sends a single row of <= 4096 columns to a full CUB
  radix sort + copy: ~220 us per call on a K40. Above 4096 it uses the multi-kernel radix select (10 launches).
- Patch 0048: one block per row (512 threads), the row's keys in shared memory (rows up to ~10k columns, i.e. ~40k
  context), radix-16 select with per-thread register counters (no shared atomics: on cc < 5.0 they are lock loops, and
  the top digits of similar floats all land in 2-3 bins), then an ordered ballot compaction - ascending columns,
  ties from the lowest column, deterministic, one launch. Default on, `KG_TOPK=0` = upstream dispatch.
  test-backend-ops TOP_K 536/536 on both cards.
- A/B (llama-bench, alternating):

  | | upstream | multi-kernel radix select (`KG_TOPK=1`) | one-block 0048 |
  |---|---|---|---|
  | tg64 @ d8192 | 37.38 / 37.52 | 38.24 / 38.00 | **39.92 / 39.46** |
  | tg64 @ d16384 | 34.91 / 36.93 | 36.72 / 37.28 | **37.51 / 39.18** |
  | tg128 @ d8192 | 39.68 / 39.65 | | **42.28 / 42.25 (+6.6 %)** |

  tg128 @ d0 44.42 / 44.43 -> 44.34 / 44.38, pp512 @ d0 and @ d8192 unchanged (245-250, 218-220).
- llama-server, MTP n-max 1, summarise a 4.2k / 8.1k-token prompt (no thinking), 2 rounds: 46.85 -> **48.4**,
  48.35 -> **49.95** (+3.3 %), same drafts and acceptance.
- Left at depth: the flash_attn_tile rows kernel (~2.1k rows, ~1 MB K+V per device per layer in 70-97 us = 10-15 GB/s,
  grid = 1 block per SM on the K40m by occupancy) - ~1 ms per token per device, PLAN.

### Patch 0049: smaller K tile for the ncols-8 FA tile config (2026-12-17)
- The QSA sparse decode kernel `flash_attn_tile<256,256,1,8,...,use_sparse>` (fp32 config table, Kepler) used a
  32 x 256 float K tile: 42.5 KB shared memory -> 1 block per SM on the K40m (48 KB), 2 on the K40c (112 KB), which is
  the grid 15 / 30 and 97 / 69 us per call in the 0048 profile. Config `(8, 256 threads, occ 2, nbatch_fa 32,
  nbatch_K 256)` -> `nbatch_K 64`: 17.9 KB, 2 blocks/SM on both cards (128 regs, the occupancy-2 cap).
- A/B with two library builds, alternating (llama-bench, 2 passes): tg128 @ d8192 42.36 / 42.08 -> **42.70 / 42.69
  (+1.1 %)**; tg128 @ d0 44.46 / 44.24 vs 44.24 / 44.32 and pp512 @ d0 / d8192 unchanged within noise.
- Small because the kernel stays latency-bound (~2.1k gathered rows, K/V loaded per 32-row batch then a barrier);
  the real fix is a decode-specific rows kernel (PLAN queue 5).

### GEMV load-latency hypothesis: refuted for the expert GEMVs (2026-12-17, `bench/moeprod.cu`)
- In-situ (kprof3 at d0, per call, K40m / K40c): iq4_xs gate+up GLU 59.9 / 51.0 us (4.46 MB, 74 / 87 GB/s, 24 layers),
  q4_K GLU 47.8 / 45.9 (4.72 MB), q4_K down 32.5 / 31.3 (2.36 MB, 72 / 75 GB/s), q5_K down 38.7 / 37.0 - together
  ~3.6 ms per token on the K40m. Tensor-split shapes: 8 experts x 256 rows x K 2048 (gate/up) and 2048 rows x K 256
  (down) per card, so a gate/up warp only runs 2 K steps.
- Microbench with the production kernels compiled in (`#include "kepler-gemv.cu"`), 64 distinct expert sets per CUDA
  graph so the weights come from DRAM, vs the production indexing and loads with the arithmetic replaced by XORs, vs a
  plain read of the same bytes:

  | per card | K40m | K40c |
  |---|---|---|
  | iq4_xs GLU production <R4 NW4 MINB4> | 52.9 us (84 GB/s) | 45.8 (97) |
  | same loads, no arithmetic | 29.8 (150) | 27.4 (163) |
  | plain read of the 8+8 experts | 25.9 (172) | 26.1 (171) |
  | q4_K GLU <4,2,10> / <4,8,2> | **41.8** / 49.1 | **37.8** / 39.9 |
  | q4_K down narrow <4,2,10> / <4,8,2> | **24.0** / 28.6 | **22.8** / 23.9 |
  | q4_K down plain read | 13.4 (177) | 13.4 (176) |

- The production load pattern costs ~15 % over a plain read; the arithmetic costs ~75-80 % on top. So the expert
  GEMVs are issue-bound (iq4_xs codebook lookup + byte->float PRMTs, q4_K unpack), not load-latency-bound; hand-ordering
  loads in SASS cannot recover the gap (matches the 2026-12-16 ctrl-word result). The lever is fewer integer ops per
  weight, i.e. the format (PLAN stage 3). Other R/NW/MINB configs for iq4_xs: 52.6-56.6 us, nothing better.
- Side results: q4_K is 21 % faster than iq4_xs for the same gate/up shape (41.8 vs 52.9 us on the K40m) despite
  6 % more bytes - candidate for the iq4_xs layers if quality allows (needs a re-quantisation from BF16, not from
  iq4_xs). On the K40c the K40m config <4,2,10> beats its own for q4_K (37.8 vs 39.9, 22.8 vs 23.9 us): ~60 us per
  token, for the shape autotuner.
- Also found in that profile: 0048's top-k ran 10x per token at d0 too (k = ncols = 64) at 33.7 us each - fixed by
  an early exit (below).

### Patch 0050: top-k early exit (2026-12-17)
- 0048's one-block radix-16 select always ran all 8 passes. Once the chosen prefix bin holds exactly the remaining
  rank the selection is fixed: stop and compact with the mask reached so far. Always true when k == ncols (QSA
  indexer at short context, n_pool + 64 <= 512).
- A/B two library builds, alternating, llama-bench 2 x r2: tg128 @ d0 **44.10 -> 44.76 (+1.5 %)**, tg128 @ d8192
  42.54 -> 42.85 (+0.7 %), pp512 242.1 -> 247.5, pp @ d8192 unchanged. TOP_K 536/536 on both cards.

### Bit-plane MTP sketch scorer (2026-12-17, `KG_SKETCH_BP`, default 5; 0 = the 0041 nibble table)
- 0041's `kgs_score` looked up a 40 KB nibble table of x (512 data-dependent LDS per row, bank conflicts, 1 block/SM on
  the K40m): ~355 us per card per draft step vs a 126 us plain read of the 31.8 MB of bits.
- New: x quantised per 128-column group to signed B-bit integers (two's complement, symmetric scale), bit planes built
  with ballots (B x 64 words in smem, warp-broadcast reads); per row and group 4*B POPCs, per-plane counts shifted
  once per group. POPC (32/clk/SM on Kepler) is the limit, so the first version with an extra popc(w) for a min offset
  and per-word shifts was slower (B=5: 274 us). Synthetic (`bench/kgsbp.cu`, 124160 rows): table 354 / 334 us
  (K40m / K40c), B=4 189, **B=5 208**, B=6 219, B=8 291 us.
- Recall on the real q6_K lm_head + 363 real inputs (`bench/sketchbp.cu`, global argmax kept): table 351 / 360 (two
  vocab halves), B=4 349 / 360, B=5 351 / 361, B=6 350 / 360, B=8 351 / 360. The inputs have outlier channels (max |x|
  13 rms on average, up to 30; ~8 channels > 4 rms per vector), but the per-group scale keeps them local: an exact
  tail for the largest |x| per 32-column word (left out of the planes) changed nothing (350-351 / 360) and cost
  ~10 us, so it was dropped. The 1-bit row sketch itself, not the x quantisation, decides the recall.
- MTP n-max 1, 6 prompts (EN explanation / Python / story / RU / bash / history), CLI tensor 50/50: acceptance table
  81.35 %, B=4 81.29, B=5 81.78 (outlier-tail variant 81.18); per prompt within +-1.5 points in both directions
  (single candidate flips, 1 token = 0.6 point). t/s mean of 5 prompts 49.89 -> 50.38 (+1 %).
- Also: the sketch cache (~32 MB per card, raw cudaMalloc keyed by the weight address) is now freed in
  `buffer_free_buffer` (stale-sketch reuse if another model lands at the same address).

### Negative: MTP n-max 2-3 gated by `--spec-draft-p-min` (2026-12-17)
- llama.cpp's MTP drafter stops a draft when the top probability < p_min (default 0: all earlier n-max 2/3 runs were
  ungated). Idea from seppia (cumulative peak-probability tau). Measured: n-max 1 + p_min 0.3: unchanged (the first
  draft is rarely that unsure). n-max 2 p_min 0.6 / 0.8 and n-max 3 p_min 0.8 / 0.9: **18-25 t/s** (EN 20.0 / 18.9 /
  18.4 / 18.1, code 25.1 / 22.8 / 21.1) vs 40 ungated n-max 2 and ~50 n-max 1, although acceptance was 80-95 %.
- The drop is far larger than the extra verify cost (2nd draft ~11 ms verify + ~4.5 ms draft). Likely cause, not yet
  profiled: with a variable draft length the verify batch alternates between 1, 2 and 3 tokens; CUDA graphs are keyed
  per cgraph and a property change resets the warm-up (eager runs), and the llama graph + meta-backend split are
  rebuilt on the Celeron at every shape change. Needs a `GGML_CUDA_GRAPH_DEBUG` run, then per-batch-size graph reuse
  before gating can be judged; the marginal economics of a 2nd draft only pay after queue items 8/9 anyway (2nd token ~55 t/s marginal
  now vs ~50 average).

### Patch 0051 + 0046 follow-ups (2026-12-17)
- 0051 = bit-plane scorer (above) + sketch cache free + top-k `k >= ncols` fast path (no src read, no barriers) +
  deferred-AR graph checks: a replay with a pending AR prefix also compares the AR's buffer / element count / pipeline
  counter (was a bool); `ggml_cuda_ar_pipeline_free` launches and waits for pending ARs first; host helpers restore
  the current device. TOP_K 534/534 both cards, MTP output byte-identical.
- Negative (a): loading residual + gamma (and the gate expf) of `kg_ar_hc_post_rms_norm_f32` before the flag exchange,
  to overlap the 10-18 us spin. tg128 d0 / d8192 over 2 rounds: 44.71 / 44.73, 42.74 / 42.70 without vs 44.44 / 44.50,
  42.64 / 42.57 with (-0.3..-0.5 %). The loads sat before the flag publish and delayed the peer (review). Variant a2
  with publish -> loads -> wait (exchange split into `kg_ar_dt_publish` / `kg_ar_dt_wait`): tg d0 3 rounds 43.41 /
  43.29 / 43.47 vs 43.38 / 43.82 / 43.89 - not better either. Closed: the loads are L2-cheap and the spin is the peer.
- Neutral (b): `__threadfence()` instead of the system fence after the spin: 44.85 / 44.49, 42.82 / 42.70 vs the (a)
  build - noise, and the PTX memory model wants a system-scope acquire for the peer's mapped host data (2-slot
  buffer, the same address every 2nd AR). Kept the system fence; a cheaper safe variant would read the peer data
  with `ld.global.cv` (`__ldcv`) - only together with the LL-AR rewrite (queue 4).

### Logits D2H under tensor mode + patch 0052 (2026-12-17)
- `bench/d2h.cu`, logits rows of one card (124160 floats per token), 1 / 2 / 3 tokens: K40c (x4 gen2) pageable 409 /
  815 / 1013 us, pinned 296 / 587 / 878 us (1.7 GB/s); K40m pinned 80 / 155 / 229 us. llama's output buffer is
  `CUDA_Host` (pinned) and the meta backend reads both halves asynchronously, so the K40c part is what counts.
- 0052: the sketch head's row is -inf except at ~240 exact candidates; when the read goes to the same pinned host
  rows as the step before (and nothing else wrote there - other reads into the range and host buffer frees
  invalidate), a one-block kernel writes -inf at the previous candidates and the new logits through the UVA mapping
  (~1 KB over PCIe instead of 485 KB). CLI MTP 6 prompts 49.48 -> 49.89 t/s (+0.8 %, every prompt faster),
  byte-identical; server 3 x 3 +1 % with identical draft / accept counts. The CPU scan of the 248k row (~0.18 ms)
  remains - next step via llama's sampled-candidates path (`llama_get_sampled_candidates_ith`, used by
  `common_sampler::set_logits`), which also suits the verify top-K (PLAN 18b).

### Patches 0053 + 0054: compact draft candidates, top-M verify logits (2026-12-17)
- 0053: `kgs_sparse_out` (0052) also writes the ~480 sketch candidates (2 cards x 15 SMs x 16) as a compact
  {id, logit} list into pinned memory; llama's sampled-candidates accessors return it for a one-row decode, so the
  draft sampler (top-10) no longer scans 248K logits. Full row stays valid. `KG_SKETCH_CANDS=0` turns it off.
  CLI MTP 6 prompts x 2: 49.82 -> 50.04 t/s (+0.44 %), byte-identical, acceptance unchanged.
- Gotcha (0053): a CUDA graph replay runs the captured kernels without the host code, so state set in `kgs_run`
  (host) is not refreshed on replay. With a new "fresh" flag the path first worked for only 7 of 140 draft steps
  (the ones before capture). Fix: the graph keeps the sketch record of its capture and replays it on launch
  (`ggml_cuda_graph::kgs_rec`); then 140 / 140.
- 0054 (verify): per-card top-M on the GPU instead of the row copy, rows fetched lazily (PLAN 18c). Kernels
  (`bench/ktm.cu`): 0 misses in 200 random rows, 64-81 candidates for M = 64. Selection first as a bitonic sort of
  the 1024 maxima in shared memory: 110 us per call (55 barrier stages dominate); radix select over 16 key bits,
  one barrier per bit: 33 / 40 / 49 us for 1 / 2 / 3 rows (vs 296 / 587 / 878 us pinned copy on the K40c).
- Two bugs on the way, both visible as different output (acceptance 83.6 -> 80.4 %) and every top-M query
  returning -1: (1) one record per device was shared by the target and the draft context - the draft's read
  replaced the target's pending rows (now 4 per device, LRU, evicted pending rows copied first, llama drops its
  own at the next decode); (2) the overlap check used the span [first row, last row] of a 2D read, but the two
  cards' slices of the same rows interleave in host memory, so card 1's read dropped card 0's pending rows, which
  were then never copied. Fix: slice-by-slice overlap.
- Results: CLI MTP 6 prompts x 2: 50.08 -> 50.56 t/s (+0.96 %), byte-identical; row 0 140 / 140 and row 1
  117 / 117 verify rows took the path, 0 fetches. temp 0.8 top-k 40 and top-k 20 + penalties (prefilter_k 40 /
  36 <= M): byte-identical, no fetch; penalties last_n 64 (prefilter_k 104 > M): fallback via lazy fetch,
  byte-identical, but 2 % slower than plain copies (synchronous fetch) -> 64-decode backoff after a fetch.
  llama-server 3 x 3: identical draft / accept counts, tg 48.81 -> 49.27 (+0.9 %).
- Smaller than the estimated 2-2.5 %: the K40c copy partly overlapped with the K40m half and the CPU work already.

### Patches 0055 + 0056: lazy logits lifetime, q6_K lm_head K-split GEMV (2026-12-17)
- 0055: lifetime follow-up to 0054 (`~llama_context` drops pending lazy logits rows for pageable output buffers;
  `ggml_backend_cuda_buffer_free_buffer` forgets records whose device rows lived in the freed compute buffer).
- 0056 (PLAN item 9b): `kepler_gemv_q6_K_kq<NC,RPW,RB,MINB>` splits K = 2048 (`nb == 8`) across the 4 warps of a
  128-thread CTA (warp `q` decodes blocks `q` and `q+4`), cutting `x` registers from 80/col (`st2`: 246 regs, 8 warps/SM
  on K40m) to 20/col, with persistent CTAs, RB-row load batching, butterfly warp reduction and double-buffered smem sum.
  Dispatched for `lm_head` (`nb == 8`, `nrows >= 65536`, 1 channel, `NC = 2..4` both cards and `NC = 1` on cc 3.5;
  `KG_Q6_KQ=0` disables).
- `bench/q6mc.cu` (one card, 124160 x 2048, K40m / K40c us, read floor ~790):
  - NC = 2: `st2` 2868 / 1915 -> `kq<2,4,2,6>` **1880 / 1859** (-1.0 ms on K40m; eliminates the K40m vs K40c imbalance)
  - NC = 3: `mc`  3602 / 2479 -> `kq<3,4,4,4>` **2502 / 2446** (-1.1 ms on K40m)
  - NC = 1: `st`  1552 / 1189 -> `kq<1,8,2,6>` **1465** / 1505 (kept on cc 3.5 only)
- Full A/B (`/opt/llm/tmp/kqab.log`, `KG_Q6_KQ=0/1`, tensor 50/50, CLI MTP n-max 1, 6 prompts x 2 runs):
  - p1 (hash table): 51.12/51.25 -> 52.70/52.53 (**51.19 -> 52.62**, +2.79 %)
  - p2 (Python INI): 55.27/55.19 -> 56.99/56.45 (**55.23 -> 56.72**, +2.71 %, peak **56.99 t/s**)
  - p3 (story): 45.66/45.70 -> 46.80/46.68 (**45.68 -> 46.74**, +2.31 %)
  - p4 (RU TCP): 47.95/48.02 -> 49.27/49.43 (**47.99 -> 49.35**, +2.85 %)
  - p5 (bash rsync): 53.33/53.44 -> 55.11/54.90 (**53.39 -> 55.00**, +3.03 %)
  - p6 (history): 50.44/50.47 -> 51.70/51.67 (**50.45 -> 51.68**, +2.44 %)
  - **6-prompt mean: 50.65 -> 52.02 t/s (+2.70 %)**, all 6/6 outputs byte-identical (md5 match).
- `llama-bench tg128` (`KG_XR=0`, 4 alternating runs): `kq0` 43.78 / 43.73 (43.76) -> `kq1` 43.92 / 43.83 (**43.88**, +0.3 %).

### Patch 0057: K-split q8r_t2 and narrow_t2 multi-column GEMV (2026-12-17)
- PLAN item 9a: `kepler_gemv_q8r_t2<NW,RPW,RB,MINB,NC,PF,GLU,FUSED>` uses 2 threads per `q8_0` block (16 weights = one
  `LDG.128` per lane), keeps `x` permanently in registers (`16*NC` floats/lane, eliminating L2 `x` re-reads), unpacks
  each `int8 -> float` (`I2F` exact) once across all `NC` columns, and reduces via a 5-shuffle butterfly tree into
  double-buffered shared memory. Also handles `hc_down_inject` (`FUSED=true`: `SCALE + SILU`) and `shexp` SwiGLU +
  MoE-tail gate (`GLU=true`).
- Hidden bottleneck found via `cuobjdump`: `kepler_gemv_q8r_narrow` (`K=256/512`) had `MINB=8` (64-reg cap) while
  holding `float4 xv[NC][8]`, spilling **104 / 136 / 328-344 B/thread** to local memory at `NC = 2 / 3 / 4`; `q8r` GLU
  at `NC = 4` also spilled 192 B/thread. Added `kepler_gemv_q8r_narrow_t2` (2 lanes/block, `16*NC` floats/lane, 1x I2F,
  `STACK:0 LOCAL:0`).
- Negative on `NC = 1`: `t2` beat `base` on standalone `attn_qkv_gate` (75.1 -> 62.5 us K40m, 70.3 -> 63.5 us K40c),
  but end-to-end `tg128` was flat (44.14 -> 44.08 t/s, -0.14 %) so `t2` is restricted to **`NC >= 2`** (leaving `tg128`
  untouched and byte-identical). Also negative: `PRMT` (`KG_B2F16`) gave `maxdiff = 3.77e-3` (16-bit mantissa loss) vs
  `1.14e-5` for exact `I2F` -> kept exact `I2F`.
- `bench/q8rmc.cu` (K40m / K40c us, all `STACK:0 LOCAL:0`):
  - `attn_qkv_gate [6144x2048]`: NC=2 83.6 -> **73.1** K40m (kept `base` 66.2 on K40c); NC=3 137.0/96.1 -> **84.5/83.8** (1.62x/1.15x); NC=4 184.0/141.6 -> **91.9/92.4** (2.00x/1.53x)
  - `wo [2048x4096]`: NC=2 74.6/67.0 -> **49.6/50.2** (1.50x/1.33x); NC=3 92.0/76.4 -> **60.3/60.3** (1.53x/1.27x); NC=4 125.8/108.0 -> **63.8/63.7** (1.97x/1.70x)
  - `hc_down_inject [260x8192]`: NC=2 23.8/22.4 -> **21.7/21.6**; NC=3 36.0/36.2 -> **22.3/22.3** (1.62x); NC=4 57.9/58.3 -> **29.4/29.6** (1.97x)
  - `shexp GLU [256x2048]`: NC=2 12.8 -> **10.8**; NC=3 17.2/16.8 -> **14.3/14.3**; NC=4 32.8/31.3 -> **15.1/15.3** (2.17x)
  - `narrow hc_up [8192x256]`: NC=2 22.8 -> **17.3** K40m; NC=3 26.2/23.7 -> **21.0/18.2**; NC=4 49.2/69.0 -> **26.9/21.2** (1.83x/3.25x)
- Verification: `test-backend-ops -o MUL_MAT -p type_a=q8_0` (`GGML_CUDA_KEPLER_Q8R=2`): **128/128 pass** on both CUDA0 and
  CUDA1. KLD (`llama-perplexity -f README.md -c 128 --chunks 2 -ub 1..4` vs `KG_Q8R_T2=0`): PPL 1.6255 vs 1.6261 base
  (ub=1..3; 1.6225 at ub=4), `Cor = 99.63%`, `Same top-1 = 98.41%` (within FP reduction-order noise floor, cf. 0029
  `KG_Q8R_CFG=3` at 98.0%). `KG_Q8R_T2=0` disables.
- `llama-bench` (`-sm tensor -ts 50/50 -p 1,2,3,4 -n 0 -r 10`, alternating `0/1/0/1`, `KG_XR=0`):
  - `pp2`: 66.10 -> **67.60 t/s** (`30.26 -> 29.59 ms`, **+2.26 %**)
  - `pp3`: 70.90 -> **79.46 t/s** (`42.31 -> 37.75 ms`, **+12.07 %, -4.56 ms**)
  - `pp4`: 68.42 -> **87.79 t/s** (`58.46 -> 45.56 ms`, **+28.31 %, -12.90 ms**)
- Full CLI MTP A/B (`/opt/llm/tmp/q8t2_ab.log`, `KG_Q8R_T2=0/1`, tensor 50/50, n-max 1, 6 prompts x 2 runs; deterministic
  across r1/r2 on all 6 prompts; FP reduction-order tie flips branch on p1/p3/p4/p6):
  - Byte-identical prompts: **p2 (Python INI)** `56.85 -> 58.29 t/s` (+2.53 %, peak **58.42 t/s**); **p5 (bash rsync)** `54.98 -> 56.23 t/s` (+2.28 %).
  - Per-step time across all 6 prompts (acceptance-independent): `34.96 -> 34.17 ms/step` (**-0.79 ms/step, +2.31 %**).
  - Raw 6-prompt CLI MTP mean: `52.02 -> 53.71 t/s` (+3.25 %: p1 52.58->52.56, p2 56.85->58.29, p3 46.91->51.14, p4 49.18->51.17, p5 54.98->56.23, p6 51.62->52.95).

### Patch 0058: per-n_tokens decode graph cache (2026-12-17)
- PLAN item 16: closes the 3-layer graph-rebuild cascade when `ubatch.n_tokens` varies across decode steps (`p_min`
  gating, `n-max >= 2`, draft catch-up vs 1-token decode, or multi-request `llama-server`):
  - `llama_context`: lazy 4-slot `decode_cache` (`n_tokens` in 1..4, `n_outputs > 0`), each holding its own
    `{llm_graph_result, ggml_backend_sched}` with a tight compute buffer (~10-20 MB/card), plus `active_sched()`
    and `reset_decode_cache()` on reserve / `memory_update` / teardown.
  - `ggml-backend-meta`: 6-slot LRU `graph_cache` keyed by `cgraph->uid` + 16-slot lazy LRU `stc_compute` containers
    verified by per-buffer slot epochs; each cached subgraph is sized exactly to its own node count (~30x less host
    RAM and faster hash resets than `max_nnodes`). `KG_GRAPH_CACHE=0` disables both caches.
- Variable draft length (`p1`, `n-max 2`, `--spec-draft-p-min 0.70`, tensor 50/50):
  - `KG_GRAPH_CACHE=0`: `19.55 t/s` (`13.20 s`, `graphs reused = 43`, 90 full rebuilds)
  - `KG_GRAPH_CACHE=1`: **`45.57 t/s`** (`5.66 s`, **2.33x**, byte-identical MD5 `534c34c7`, `graphs reused = 126`, 4 initial allocs / 0 changed-size reallocs).
- `llama-server` MTP `n-max 1` (`srvhash.sh` 3 rounds x 3 prompts, tensor 50/50):
  - Warm r2+r3 mean: `52.92` (`gc=0`: p1 52.08, p2 52.06, p3 54.63) -> **`54.43 t/s`** (`gc=1`: p1 52.77, p2 **53.64** [+3.0 %, byte-identical `145/109`], p3 **56.88**, peak `tg_3s` **60.86 t/s**; **+2.85 %** overall); `pp` also faster (44.2 -> 54.8 t/s on p2).
  - Checked p3 divergence (`143/112` vs `136/118`): isolated single-request test (`srvdiff2.sh`) reproduced the exact
    same deterministic output (`1c7b5038`, identical across r1/r2) on a fresh server — caused by `gallocr` compute
    buffer layout (`kg_overlap` in 0040 `dsv4_hc_post_rms_norm_split_f32` flipping 1 ULP tie at char 231 after 60
    identical tokens), not cross-request cache state. `p1` and `p2` are 100 % byte-identical across full reasoning text.
- MTP `n-max 2/3` with `p_min` after 0056+0057+0058 (`KG_GRAPH_CACHE=1`, original MTP head):
  - `p2` (Python INI): `n-max 1 p_min=0` **57.80 t/s** (34.08 ms/step, 96.95 % accept) vs `n-max 2 p_min=0` 54.63 t/s
    (45.85 ms/step, 75.2 % accept) vs `n-max 2 p_min=0.75` 49.52 t/s (44.50 ms/step, 92.5 % accept, 107/113 graphs reused)
    vs `n-max 3 p_min=0.80` 45.72 t/s.
  - `p3` (story): `n-max 1 p_min=0` **50.86** vs `n-max 1 p_min=0.45` 47.08 vs `n-max 2 p_min=0.70` 42.87.
  - Why `n-max 2 + p_min` still trails `n-max 1`: even with 0 graph rebuilds, `speculative.cpp` runs the 2nd draft
    step (~5.0 ms on 2 cards) *before* checking `p_2 < p_min`, so discarded 2nd drafts still pay +5.0 ms for 0 tokens.
    Re-evaluate `n-max 2 + p_min` after item 8 (draft head on 1 card, ~2.5 ms).

### Patches 0059 + 0060: graph-cache tg128 fix, deferred AllReduce ld.cv + 4 flags + LL-64 / half-wire study (2026-12-17)
- **0059 (`0058` follow-up):** `0058` caused a `-1.1 t/s` `llama-bench tg128` regression (`43.90 -> 42.78 t/s`) because
  private compute buffers (`alloc_buffer` in `ggml-backend-meta.cpp`) allocated 16 `stc_compute` slots, opening fresh
  virtual slots + triggering 162x `cudaGraphInstantiate` across bench reps, plus single-token runs created an unused
  `decode_cache[0]` scheduler. Fixed with `n_stc_slots = 2` on `alloc_buffer` (16 kept on shared weight/KV
  `alloc_buffer_n`) + `seen_multi_tok` guard in `llama_context`. Restored `tg128`: `GC=1` **44.02 ± 0.47** vs `GC=0`
  43.95 ± 0.57 t/s, while keeping `p1 n-max 2 p_min=0.70` at **45.55 t/s** (byte-identical MD5 `534c34c7`).
- **0060 (PLAN item 4 — AllReduce, `bench/arll.cu` + `bench/arll2.cu` on 2x K40m x16 + K40c x4):**
  - **Negative — literal LL-64 (`{val, token}` 8B, 2x wire bytes):** standalone `19.4 -> 22.8 us` (1 tok), `29.4 -> 39.9 us`
    (2 tok), `39.5 -> 58.3 us` (3 tok) — K40c PCIe 2.0 x4 (~1.5 GB/s) is bandwidth-bound at 2x bytes.
  - **`flag_cv` (drop 3rd `__threadfence_system()`, read peer with `ld.global.cv`, 4 arrival flags `KG_AR_DT_FLAGS=4`):**
    standalone `19.4 -> 18.0 us` (1 tok), `29.4 -> 27.9 us` (2 tok), `39.5 -> 37.9 us` (3 tok) — clean `-1.5 us/AR`,
    100 % bit-identical F32. Enabled by default (`KG_AR_FMT=0`).
  - **Half-wire `FP16` / `BF16` (`KG_AR_FMT=1/2`, symmetric `q(mine)+q(peer)` for cross-card bit identity):**
    standalone `19.4 -> 12.8 us` (1 tok), `29.4 -> 17.8 us` (2 tok), `39.5 -> 22.8 us` (3 tok). Full-model KLD (`llama-perplexity`):
    `KG_AR_FMT=1` (`FP16`) very clean (`Mean KLD 0.0091`, `Same top-1 99.21 %`, `p1` byte-identical); `KG_AR_FMT=2` (`BF16`)
    worse (`Same top-1 96.83 %`, PPL `+0.022`). End-to-end gain of `FP16` was only `+0.3 %` (`p1`), `+0.5 %` (`tg128`),
    `+1.5 %` (`pp3`) because K40c (x4) finishes early and stages before K40m arrives, so K40m (x16, ~6 GB/s) is on the
    critical path (`2.6 -> 1.3 us`). Kept default `KG_AR_FMT=0` (exact F32), `1/2` opt-in.
  - Fixed `STACK:8` spill on `kg_ar_hc_post_rms_norm_f32<512,4,1,1/2>` with `__launch_bounds__(BS, 2)`: all 9 `kg_ar_*`
    kernels verified **`STACK:0 LOCAL:0`** via `cuobjdump`.
- **End-to-end `llama-server` (`0059+0060`, `srvhash.sh` 3x3, tensor 50/50):**
  - MTP `n-max 1` warm r2+r3 mean: `54.43 ->` **`54.94 t/s`** (`+0.94 %`: p1 `53.29/53.51`, p2 `54.13/54.09`, p3
    `57.37/57.22`), identical draft/accept (`147/107`, `145/109`, `136/118`) across all prompts.
  - Plain decode (no MTP) warm r2+r3 mean: **`46.37 t/s`** (`46.57 / 46.50 / 45.72 / 46.41 / 46.53 / 46.47`).

### Negative / Neutral: Draft head (`blk.40`) on ONE card (PLAN item 8, 2026-12-17)
- Tested pinning `blk.40` (30 tensors, 594 MB total, 566 MiB VRAM) and its KV/indexer cache to a single physical GPU
  (`KG_MTP_DEV=1` K40c or `0` K40m) under `-sm tensor -ts 50/50`, keeping `lm_head` on `Meta` (3 splits: `CPU -> CUDA1 -> Meta`,
  zero AllReduces in `blk.40`, `h_nextn_dev` on `CUDA1` for `n-max >= 2`).
- Measured (`p1`, `-lv 4`, `dur(g)` = total `draft-mtp` generation time):
  - `n-max 1` (143 calls, identical 115/143 = 80.42 % accept, byte-identical MD5 `34cd8199`):
    - `Meta` (2 cards): `52.39 t/s`, `dur(g) = 574.7 ms` (`4.02 ms/call`)
    - `CUDA1` (K40c): `52.55 t/s`, `dur(g) = 569.6 ms` (`3.98 ms/call`, `-0.035 ms/call`, `+0.3 %`)
    - `CUDA0` (K40m): `52.07 t/s`, `dur(g) = 577.0 ms` (`4.03 ms/call`, `-0.6 %`)
  - `n-max 2` (115 rounds / 229 drafts, identical 143/229 = 62.45 % accept):
    - `Meta`: `47.46 t/s`, `dur(g) = 839.7 ms` (`3.67 ms/draft`)
    - `CUDA1`: `47.82 t/s`, `dur(g) = 811.8 ms` (`3.55 ms/draft`, `-0.12 ms/draft`, `+0.75 %`)
- Why it didn't pay off (reverted; not worth +297 MB VRAM imbalance on CUDA1): `blk.40` only has 2 ARs (~36 us), and
  moving it to 1 card doubles the per-card `Q5_K` weight reads/unpacks — compounded by discovering that **all 17 dense/HC/
  shexp/`eh_proj` weights in `blk.40` (38.25 MB) are `Q5_K`**: `eh_proj` (`NC=8` on 80-97 % of steps due to merged
  catch-up) misses `kepler_gemv` (`max_cols=4`) and falls back to slow `mmvq`, while `NC=2..4` `Q5_K` runs 1-col loops.
  Replaced by PLAN item 22 (repack `blk.40` dense `Q5_K -> q8r`).

### Microbench: Fused F16 MoE router + late-softmax top-8 + 257th shexp gate (`bench/router_f16.cu`, 2026-12-17)
- Qwen4 router `[2048 x 256]` F32 (2.10 MB/layer = 84 MB/tok mirrored) -> F16 (1.05 MB/layer = 42 MB/tok), fused with
  257th `shexp` gate row and last-CTA top-8 (exact softmax-after-top8 identity skips 248 `expf` calls; all kernels
  `STACK:0 LOCAL:0`, `ids=OK`, `max_w_err = 2.9e-5`..`3.1e-5`):
  - `K40m` (us, 200-launch CUDA graph):
    - `NC=1`: `R0_f32 + T0_warp` **28.21** -> `F_f16(8,1) fused warp` **17.47** (**-10.74 us/layer, -0.43 ms/tok**); `fused rank` 20.56 (slower)
    - `NC=2`: **28.71** -> **21.31** (**-7.40 us/layer, -0.30 ms/step**); `fused rank` 34.41
    - `NC=3`: **33.11** -> **24.13** (**-8.98 us/layer, -0.36 ms/step**); `fused rank` 47.43
    - `NC=4`: **38.39** -> `F_f16(4,2) fused warp` **29.53** (**-8.86 us/layer**)
  - `K40c` (us): `NC=1` 24.62 -> **17.67**, `NC=2` 26.32 -> **21.33**, `NC=3` 32.15 -> **24.22**, `NC=4` 37.08 -> **29.50**.
- Rank-counting top-8 refuted on Kepler; `topk8_warp_late` with parallel warps per token wins cleanly at all `NC=1..4`.

### Patch 0061: fused F16 MoE router + late-softmax top-8 (`KG_ROUTER_F16`, 2026-12-17)
- Integrated `bench/router_f16.cu` into `fusion.cu` (`ggml_cuda_try_fuse_moe_router_topk`) + `kepler-gemv.{cuh,cu}` +
  `ggml-cuda.cu` (`buffer_free_buffer` cleanup hook). Default ON (`KG_ROUTER_F16=0` disables).
- Converts each mirrored `ffn_gate_inp` `[2048 x 256]` F32 weight (2.10 MB/layer = 84 MB/tok) lazily once to F16
  (1.05 MB/layer = 42 MB/card) and fuses `MUL_MAT + SOFT_MAX + TOP_K + GET_ROWS + SUM_ROWS + DIV + SCALE` into 1
  kernel (`kepler_router_f16_topk8_kernel<NC,NW,RW>`, `NC=1..4`) using the exact softmax-after-top8 identity (for
  unbiased `SOFTMAX + RENORM`, the full-vocab denominator cancels out -> skips 248 `expf` calls per token).
- Spill check (`cuobjdump --dump-resource-usage`): all 4 kernels `NC=1..4` **`STACK:0 LOCAL:0`** (`REG:46/60/75/76`).
- Quality / KLD (`llama-perplexity -f README.md -c 128 --chunks 2 -ub 1` and `-ub 2`, `KG_ROUTER_F16=1` vs `0` base):
  - `ub=1`: `Mean PPL(Q) = 1.621030` vs `base 1.625512`, `Cor = 99.77 %`, `Mean ln(PPL(Q)/PPL(base)) = -0.002761`, **`Same top-1 = 100.000 ± 0.000 %`**.
  - `ub=2`: identical (`Mean PPL(Q) = 1.621030`, `Cor = 99.77 %`, **`Same top-1 = 100.000 ± 0.000 %`**).
- End-to-end A/B (`KG_ROUTER_F16=0` vs `1`, tensor 50/50, `KG_XR=0`):
  - **`llama-server` MTP `n-max 1` (`srvhash.sh` 3x3 warm r2+r3 mean):** `54.94 ->` **`56.82 t/s` (`+3.42 %`)**!
    Per-prompt warm r2/r3: p1 `55.50 / 56.00`, p2 `55.73 / 55.62`, p3 **`58.99 / 59.07 t/s`**!
  - **`llama-bench` (2 alternating rounds):**
    - `tg128`: `43.98 ->` **`44.92 t/s` (`+2.14 %`)**
    - `pp2`: `67.15 -> 67.32 t/s`
    - `pp3`: `79.93 ->` **`81.72 t/s` (`+2.24 %`, `37.53 -> 36.71 ms`)**
    - `pp4`: `85.94 ->` **`93.31 t/s` (`+8.58 %`, `46.54 -> 42.87 ms`)**
  - **CLI MTP `p1`:** `52.47 ->` **`55.77 t/s`** (`-1.10 ms/step`).
- Open follow-up: fold 257th `shexp` gate row into the same fused router kernel to unblock `0047` MoE-tail epilogue for MTP.

### Patch 0062: 2-bit Lloyd-Max bit-plane sketch for target `lm_head` (`KG_TARGET_SKETCH`, 2026-12-17)
- PLAN item 21: `output.weight` `q6_K_kq` still took `1.46 / 1.88 / 2.50 ms` for `NC=1/2/3` (`420 MB/tok` across 2 cards).
- Design (`bench/sketch2b.cu`, `ggml/src/ggml-cuda/kepler-gemv.cu`, default ON, `KG_TARGET_SKETCH=0` disables):
  - Shares the 1-bit sign plane `bits` (`b_hi = (c >= 0)`) with the MTP draft sketch and lazily builds a 2nd bit plane
    `bits_lo` (`+31.8 MB/card`, freed in `buffer_free_buffer`) using symmetric Lloyd-Max 4-level quantization
    `q = 4*b_hi + 2*b_lo - 3 in {-3, -1, +1, +3}` (`tau = 0.9816 * sigma`, exact least-squares `scale2[r]`), keeping
    column mean `mu` (8 KB) on device.
  - `kgs2_score_bp<NC, 4, RPT>` (`KGS2_NT = 512`, `grid = 2*nsm = 30`, `B = 4` bit-planes of `x` per 128-col group)
    writes **calibrated finite 2-bit approximate logits** (`scale2[r]*(2*(2*dot(b_hi,x)+dot(b_lo,x)) - 3*sum(x)) + dot(mu,x)`)
    for all 124,160 rows/card, then `kgs2_rescore` overwrites the top `30*16 = 480` candidates/card (**960 total**) with
    exact `q6_K` logits — keeping the full softmax denominator finite for `temp > 0` / `top_p` / `min_p` / `penalties`
    and remaining 100 % compatible with `0054` `KG_LOGITS_TOPM=64`.
- Microbench (`bench/sketch2b.cu`) & `cuobjdump` resource check:
  - `kgs2_score_bp<1,4,2>`: **308.9 / 333.5 us** (K40m / K40c), `REG:63 STACK:0 LOCAL:0` (vs `1465 us` `q6_K_kq`)
  - `kgs2_score_bp<2,4,1>`: **489.1 / 490.9 us**, `REG:64 STACK:0 LOCAL:0` (vs `1880 us`)
  - `kgs2_score_bp<3,4,1>`: **754.0 / 757.3 us**, `REG:64 STACK:0 LOCAL:0` (vs `2502 us`)
  - `kgs2_rescore`: `REG:40 STACK:0 LOCAL:0`; `kgs2_build_bits_lo`: `REG:32 STACK:0 LOCAL:0`.
- Quality / KLD (`llama-perplexity -f README.md -c 128 --chunks 2 -ub 1` and `-ub 2`, `KG_TARGET_SKETCH=1` vs `0` base):
  - `ub=1` and `ub=2` identical: `Mean PPL(Q) = 1.621456` vs `base 1.621030`, **`Mean ln(PPL(Q)/PPL(base)) = 0.000263 ± 0.002697`**,
    **`Cor = 99.98 %`**, `RMS Δp = 1.537 %`, **`Same top-1 = 100.000 ± 0.000 %`**.
- End-to-end A/B (`KG_TARGET_SKETCH=0` vs `1`, tensor 50/50, `KG_XR=0`):
  - **CLI MTP (`llama-speculative-simple`, 4/4 tests 100 % byte-identical MD5 + identical draft/accept):**
    - `p1` (greedy, 257 tok): `53.73 ->` **`55.93 t/s` (`+4.10 %`)**, `112/145`, MD5 `a425a07c...`
    - `p2` (Python INI, greedy, 257 tok): `56.07 ->` **`58.57 t/s` (`+4.46 %`)**, `123/134`, MD5 `cd46cead...`
    - `temp=0.8 + top-k=40 + top-p=0.95 + min-p=0.05 + repeat-penalty=1.1 (last_n=64)` (full-row fallback):
      `49.38 ->` **`51.39 t/s` (`+4.05 %`)**, `55/74`, MD5 `95de66b3...`
    - `temp=0.8 + top-k=40 + top-p=0.95 + min-p=0.05` (0054 top-M path):
      `51.82 ->` **`54.00 t/s` (`+4.21 %`)**, `57/72`, MD5 `85189e47...`
  - **`llama-bench` (`-p 2,3 -n 128 -r 3`):**
    - `tg128`: `44.84 ± 0.16 ->` **`47.48 ± 0.12 t/s` (`+5.89 %`)**
    - `pp3`: `81.58 ± 1.21 ->` **`84.05 ± 1.31 t/s` (`+3.03 %`)**
  - **`llama-server` (`srvhash.sh` 3x3 warm r2+r3 mean):**
    - **MTP `n-max 1`:** `56.82 ->` **`59.14 t/s` (`+4.08 %`)**! Per-prompt warm r2/r3: p1 `57.62 / 58.35`, p2 `58.04 / 57.93`, p3 **`61.48 / 61.41 t/s`**.
    - **Plain decode (NO MTP):** `46.37 (0060) ->` **`50.16 t/s`** (`50.31 / 50.18 / 50.30 / 49.70 / 50.24 / 50.25` — **first time breaking 50 t/s without speculative decoding!**).

### Patch 0063: repack dense `Q5_K` (`blk.40` MTP head) to `q8r` + `KG_MTP_P_NEXT` (`p_1` gate) (2026-12-17)
- PLAN items 22 & 23:
  - **`KG_Q5_Q8R=1` (default ON, `0` disables):** lazily converts dense `Q5_K` `MUL_MAT` weights (Qwen4 `blk.40` MTP
    head: 17 mats = 38.25 MB total -> ~27 MB/card in `q8r`, freed in `buffer_free_buffer`; `kg_q5_to_q8r_rows`
    `REG:29 STACK:0 LOCAL:0`) into `q8r` layout on first use, unlocking `q8r` / `q8r_t2` / `q8r_narrow_t2` / `q8r_glu` /
    `q8r_hc_pre` / `hc_down_inject` fusions and handling `eh_proj` (`NC=8`) via `q8r_t2` instead of slow `mmvq`.
  - **`KG_MTP_P_NEXT` (opt-in, default `0.0`):** in `common/speculative.cpp`, checks `cur_p->data[0].p < p_next` BEFORE
    launching the next draft step so uncertain `p_1` skips draft step 2 completely (0 wasted 2nd drafts).
- End-to-end A/B (`KG_Q5_Q8R=0` vs `1`, tensor 50/50, `KG_XR=0`, `KG_MTP_SKETCH=1`):
  - **CLI MTP `n-max 1` (100 % byte-identical MD5):**
    - `p1`: `55.95 ->` **`56.57 t/s`** (`dur(g)` draft head `575.8 ->` **`503.2 ms`**, **`3.97 -> 3.45 ms/call`, `-13.2 %`**), MD5 `a425a07c...`
    - `p2`: `58.67 ->` **`59.46 t/s` (`+1.36 %`, `-0.44 ms/step`)**, `123/134`, MD5 `cd46cead...`
  - **`llama-server` MTP `n-max 1` (`srvhash.sh` 3x3 warm r2+r3 mean):** `59.14 ->` **`60.24 t/s` (`+1.86 %`)** —
    **first time breaking 60 t/s average on 2x K40!** Per-prompt warm r2/r3: p1 `58.57 / 59.31`, p2 `59.37 / 59.28`,
    p3 **`62.45 / 62.47 t/s`** (cold r1: `52.15 / 56.97 / 61.18`).
  - **`n-max 2` + `KG_MTP_P_NEXT` sweep (original MTP head, `KG_Q5_Q8R=1`):**
    - `p1`: `p_min=0.70` (0059) `45.55` -> `KG_MTP_P_NEXT=0.90` **`53.80 t/s` (`+18.1 %`)**, `0.95` `52.71 t/s`.
    - `p2`: `p_next=0.0` `56.00` (`71.0 %` acc), `0.85` `54.61` (`78.6 %`), `0.90` `54.51` (`78.4 %`), `0.95` `55.16` (`80.0 %`).
    - Verdict: `p_1` gating is far better than `p_min`, but on the original MTP head 2nd-draft conditional accept (~53-63 %)
      sits at/below breakeven vs `n-max 1` (`59.46` / `56.57 t/s`), so `n-max 1` remains fastest; `KG_MTP_P_NEXT` kept opt-in
      for Dec-7 head evaluation.

### Microbenches: bit-exact `0x4B000000` dequant, `qsa_dec_v2`, 6-bit `q6r` (2026-12-17)
- **`bench/b2f_bench.cu` (`0x4B000000 | (q ^ 0x80) - 8388736.0f` vs `I2F` on `[6144 x 2048]` `q8r_t2`):**
  - **100 % bit-exact (`max_diff = 0.00e+00`)!**
  - `K40m`: `NC=1` `69.25 ->` **`63.96 us` (`-7.6 %`)**, `NC=2` `75.53 ->` **`66.90 us` (`-11.4 %`)**!
  - `K40c`: `NC=1` `70.62 ->` **`64.61 us` (`-8.5 %`)**, `NC=2` `76.31 ->` **`67.99 us` (`-10.9 %`)**!
- **`bench/qsa_dec_v2.cu` (`B=4` double-buffered QSA sparse decode, `D=256 GQA=8 n_rows=2112` = 2.16 MB):**
  - `NSPLITS=60`: `68.84 us` K40m / `69.39 us` K40c (`REG:46 STACK:0`, `max_err = 1.86e-8`) vs `97 us` stock `flash_attn_tile` on K40m.
- **`bench/q6r_bench.cu` (6-bit linear dense `ql` 4-bit + `qh` 2-bit + `PRMT`, 6.5 bpw, 10.22 vs 13.37 MB, all `STACK:0`):**
  - `K40m`: `NC=1` **`61.06 us` (`167.4 GB/s`, `-11.8 %` vs `I2F` `q8r`)**, `NC=2` `70.43 us`, `NC=4` `101.76 us` (`max_err = 8.77e-5`).
  - `K40c`: `NC=1` **`61.71 us` (`165.7 GB/s`)**, `NC=2` `70.60 us`, `NC=4` `102.62 us`.

### Patch 0064: bit-exact `0x4B000000` `PRMT+FADD` `int8 -> FP32` dequant in all `q8r` kernels (2026-12-18)
- Replaced `(float) (int8_t)` (`I2F`, 32 ops/clk/SMX on Kepler) with `kg_i8x4_to_f4`: `u = w ^ 0x80808080u;
  __uint_as_float(__byte_perm(u, 0x4B000000u, sel)) - 8388736.0f` (`PRMT` 93-124/clk + `FADD` 128-186/clk) across
  `kg_q8r_dot`, `kg_q8r_dot_reg`, `kepler_gemv_q8r (NC=2)`, `kepler_gemv_q8r_narrow`, `kepler_gemv_q8r_narrow_t2`,
  `kepler_gemv_q8r_t2`, and `kepler_gemv_q8r_hc_pre`. Subtracting bias BEFORE FMA preserves 100 % bit-exact IEEE-754
  values (`max_diff = 0.00e+00`), 0 VRAM, 0 KLD, zero new spills (`q8r_t2`, `q8r_narrow_t2`, `q8r NC=1..3`, `hc_pre NC=1..2`
  all `STACK:0 LOCAL:0`).
- End-to-end A/B (vs 0063, tensor 50/50, `KG_XR=0`, `KG_MTP_SKETCH=1`):
  - **CLI MTP `n-max 1` (100 % byte-identical MD5 + draft/accept):**
    - `p1`: `56.57 ->` **`57.11 t/s` (`+0.95 %`)**, `111/146`, MD5 `a425a07c...`
    - `p2`: `59.46 ->` **`59.88 t/s` (`+0.70 %`)**, `123/134`, MD5 `cd46cead...`
  - **`llama-bench`:** `tg128` `47.48 ->` **`47.81 ± 0.26 t/s` (`+0.70 %`)**, `pp3` `84.05 ->` **`84.15`**, `pp4` `93.31 ->` **`95.63 ± 0.89 t/s` (`+2.49 %`, `41.8 ms`)**.
  - **`llama-server` (`srvhash.sh` 3x3 warm r2+r3 mean):**
    - **MTP `n-max 1`:** `60.24 ->` **`60.76 t/s` (`+0.86 %`)**! Per-prompt warm r2/r3: p1 `59.24 / 59.81`, p2 `59.85 / 59.80`, p3 **`62.89 / 62.95 t/s`** (identical draft/accept `111/143`, `111/143`, `119/135`).
    - **Plain decode (NO MTP):** `50.16 ->` **`50.78 t/s` (`+1.24 %`)** (`50.81 / 50.81 / 50.83 / 50.76 / 50.72 / 50.77`).

### Patch 0065: 257th `shexp_gate` row in fused router + coalesced `narrow_t2` MoE-tail epilogue (`KG_MOE_TAIL_EPI` default ON, 2026-12-18)
- PLAN item 26: resolves why `0047` (`KG_MOE_TAIL_EPI=1`) won `+1.1 %` on plain `tg128` but regressed `-0.6..-2.3 %` in MTP (`nt=2`):
  1. Folded `shexp_gate` (`sigmoid(dot(ffn_gate_inp_shexp, x))`) into the last-CTA epilogue of `kepler_router_f16_topk8_kernel`
     (`REG:46-48 STACK:0 LOCAL:0`, 0 extra CTAs) so `ggml_cuda_kepler_gemv_glu` never launches an extra gate block.
  2. Found root cause of the remaining `-2.34 %` MTP regression (`p2` `59.95 -> 58.55 t/s` even with the 257th router row):
     in `kepler_gemv_q8r_narrow_t2`, only 2 lanes out of 32 (`ll == 0`) executed the 8-expert × `NC`-col reduction with
     uncoalesced strided reads (`30/32` lanes idle!). Staging `v` into `128-512 B` shared memory (`sh_v[NC][RPB]`) and
     running the expert sum coalesced across all `RPB * NC` threads (`STACK:0 LOCAL:0`) flipped `p2` from `58.55` to **`60.56 t/s`** (`+3.44 %` over uncoalesced, **`+1.02 %` over `0064`**, byte-identical MD5 `cd46cead...`)!
  3. Enabled `KG_MOE_TAIL_EPI=1` by default for `nt=1..4` (`KG_MOE_TAIL_EPI=0` disables), eliminating 40 launches/token +
     `k_moe_shexp_tail` on both plain and MTP.
- End-to-end A/B (`KG_MOE_TAIL_EPI=0` vs `1` coalesced, tensor 50/50, `KG_XR=0`, `KG_MTP_SKETCH=1`):
  - **CLI MTP `p2` (`123/134`, byte-identical MD5 `cd46cead...`):** `59.95 ->` **`60.56 t/s` (`+1.02 %`)**.
  - **`llama-bench tg128`:** `47.54 ->` **`48.03 ± 0.40 t/s` (`+1.03 %`)**.
  - **`llama-server` plain (NO MTP) warm r2+r3 mean:** `50.78 ->` **`51.11 t/s` (`+0.65 %`, `50.88-51.20`)**.
  - **`llama-server` MTP `n-max 1` (`srvhash.sh`):** cold r1 `52.48/57.30/61.59 ->` **`52.91 / 57.70 / 61.65 t/s`**; warm r2/r3:
    p2 `59.85/59.80 ->` **`60.19 / 60.06`** (identical `111/143`), p3 `62.89/62.95 ->` **`62.89 / 63.05 t/s`** (`118/136`, `-0.52 ms/step`),
    p1 `58.43 / 58.71` (`107/148`, 1 ULP tie flip in `w_shexp` dot, `-0.52 ms/step` per-step!).
- **BF16 audit (PLAN item 19):** all `70.78 MB` of `BF16` weights in Qwen4 are just 24 mirrored 2D `K=2048` matrices
  (`blk.1.ple_key` 33.55 MB, `blk.1.ple_value` 8.39 MB, 11x `indexer.q_proj` 23.07 MB, 11x `indexer.k_proj` 5.77 MB),
  previously falling into slow stock `mmvf` in `mm.cu`.

### Patch 0066: exact native BF16 K-split persistent GEMV (`kepler_gemv_bf16_t2`, `KG_BF16_GEMV=1` default ON, 2026-12-18)
- **Why native exact BF16 instead of `BF16 -> q8r`:** First tested lazy `BF16 -> q8r` (`37.6 MB/card`): it hit `62.92 t/s`
  server MTP / `52.23 t/s` plain / `49.02` tg128, **but** KLD check (`llama-perplexity -c 128 --chunks 2 -ub 1`) gave
  `Mean KLD = 0.012530`, `Max KLD = 0.277`, `Same top-1 = 96.825 %`. Per-tensor ablation isolated the cause to Layer-1 PLE:
  - `blk.1.ple_key.weight` `[2048x8192]` (`rel_rmse = 0.54 %`): `Mean KLD = 0.010381`, `Same top-1 = 99.206 %`
  - `blk.1.ple_value.weight` `[2048x2048]` (`rel_rmse = 0.53 %`, 481/8192 subnormal FP16 scales): `Mean KLD = 0.014671`, `Same top-1 = 96.825 %`
  - `indexer.{q,k}_proj` x11 (`28.84 MB`): `Mean KLD = 0.000002`, `Same top-1 = 100.000 %` (at `d0`)
  This confirms why `blk.1.ple_*` are kept in BF16 in the Mix quant (Layer-1 `sqrt(|s|)` gate amplifies `0.5 %` quant noise).
- **Solution (`0066`, `kepler_gemv_bf16_t2`):** Exact native BF16 persistent GEMV for `K=2048, NC=1..4` (`NW=8`, `RPW=2` for
  `nrows < 1024`, `RPW=4/8` for `nrows >= 1024`, `LDG.128` = 8 BF16 weights/lane, exact `<< 16` / `& 0xFFFF0000u` FP32
  unpack, `x` permanently in registers across row groups, butterfly warp reduce + double-buffered smem). Dispatched in `mm.cu`
  before `mmvf`. **0 MB extra VRAM**, zero conversion latency, `KG_BF16_GEMV=0` disables.
- **Spills & correctness:**
  - `cuobjdump`: all 8 instantiations (`NC=1..4`, small/big) **`STACK:0 LOCAL:0`** (`REG:30..79`, `SHARED:128..1024`).
  - Standalone FP64 unit test (`NC=1, 2`, `[8192x2048]`): `max_err = 6.68e-6 / 6.97e-6`, `0` bad.
  - Live side-by-side comparison vs `mmvf` across all 24 BF16 tensors on both GPUs (`128` tokens): **`max_diff = 2.38e-7 .. 3.81e-6`** (`0` diffs `> 1e-4`!).
  - `llama-perplexity` KLD (`ub=1` & `ub=2` identical, `KG_TARGET_SKETCH=0`): **`Same top-1 = 100.000 %`**, `Mean PPL 1.610245 vs 1.610879` (`-0.000634`), `Mean KLD = 0.004861` (MoE router-tie ULP floor from Layer-1 FP32 reduction order).
  - CLI MTP `p2`: **100 % byte-identical MD5 (`62212500bab166a2f1fbb39491b0312e`)**, `n_accept = 122` (`89.706 %`).
  - `llama-server` MTP (`srvhash.sh` 3x3): **100 % identical draft/accept** (`148/107, 142/112, 138/116`).
- **End-to-end A/B (`KG_BF16_GEMV=0` vs `1`, tensor 50/50, `KG_XR=0`, `KG_MTP_SKETCH=1`):**
  - **`llama-bench` (alternating 2x3):** `tg128` `48.08 / 48.09 ->` **`48.69 / 49.06 t/s`** (`+1.65 %`, peak **`49.06`!**), `pp3` `85.66 ->` **`87.85`**, `pp4` `95.95 ->` **`98.27 t/s`** (`40.7 ms`).
  - **CLI MTP `p2` (byte-identical):** `60.153 ->` **`60.930 t/s` (`+1.29 %`)**.
  - **`llama-server` PLAIN (NO MTP) warm r2+r3 mean:** `51.11 ->` **`51.99 t/s` (`+1.72 %`, r3 `52.05 / 52.16 / 52.18` = `52.13 t/s`!)**.
  - **`llama-server` MTP `n-max 1` warm r2+r3 mean:** **`61.95 t/s`!!** (`r2`: `59.92 / 61.48 / 64.56`, `r3`: `59.83 / 61.39 / 64.49` — p3 peak **`64.56 t/s`**!).

### Negative: Asymmetric `7/9` GDN Tensor Split (`KG_GDN_SPLIT=0.4375`, PLAN item 24, 2026-12-18)
- Hypothesis: K40m (`cc 3.5`) lagged K40c (`cc 3.7`) on dense GDN GEMVs, making K40c wait at the 80 AllReduces and hiding
  the benefit of `KG_AR_FMT=1` (FP16 AR). Implemented `KG_GDN_SPLIT=0.4375` in `llama-model.cpp` (only when `tc.tensor_axis_0`
  ends in `ssm_out.weight` — exact 7/9 head split across all 30 GDN layers, MoE & QSA stay `50/50`) plus `PARTIAL=true`
  `kepler_gemv_q8r_t2` support for `ssm_out` `a.nb == 56` (`NW=4`) and `72` (`NW=5`, all `STACK:0 LOCAL:0`).
- A/B on `0066` (alternating `llama-bench`, CLI MTP `p2` byte-identical MD5 `62212500...`, `srvhash.sh` 3x3 warm r2+r3):
  - **`50/50` (`AR_FMT=0`):** `tg128` **`48.77`**, `pp3` `87.41`, `pp4` `98.22`, CLI `p2` **`61.29 t/s`**, server MTP **`61.95`**, plain **`51.99`**.
  - **`7/9` (`AR_FMT=0`):** `tg128` `47.78` (`-2.03 %`), `pp3` `85.15`, `pp4` `94.60` (`-3.69 %`), CLI `p2` `60.01` (`-2.09 %`), server MTP `59.46` (`-4.0 %`), plain `49.73` (`-4.3 %`).
  - **`7/9` (`AR_FMT=1` FP16 AR):** `tg128` `48.37` (`-0.82 %`), `pp3` `87.51`, `pp4` `98.57`, CLI `p2` `60.84`, server MTP `61.52` (`p3 64.62`).
- **Why it lost:** After `0057` (`q8r_t2`) + `0064` (`0x4B000000`) + `0066` (`bf16_t2`), K40m and K40c are already within
  `~1 %` on dense `q8r` GEMVs (`b2f_bench.cu`: 63.96 vs 64.61 us `NC=1`, 66.90 vs 67.99 us `NC=2`). Giving K40c `9/7 = 1.286x`
  as much GDN compute made K40c (which also sits on the slow PCIe 2.0 x4 link) arrive late to every GDN AllReduce — confirmed
  by `KG_AR_FMT=1` suddenly adding `+2.06 t/s` (`59.46 -> 61.52`) on `7/9`, yet still trailing `50/50`. Reverted cleanly.

### Neutral: Custom QSA sparse decode kernel (`kepler_qsa_dec_v2`, PLAN item 5, 2026-12-18)
- Integrated `bench/qsa_dec_v2.cu` (`B=4` collaborative double-buffered 8 KB smem, `NSPLITS=60` for `n_q=1` / `30` for
  `n_q=2..4`, `ex2.approx.f32`, all 4 kernels `STACK:0 LOCAL:0`, `REG:56/63/107`) into `fattn-tile.cuh` (`KG_QSA_DEC=0/1`).
- Alternating `llama-bench` (2x3, tensor 50/50, `0066` base):
  - `tg128 @ d8192`: `KG_QSA_DEC=0` **`47.88 / 47.75`** (`47.82` mean) vs `KG_QSA_DEC=1` `47.76 / 47.58` (`47.67`, `-0.3 %`).
  - `pp2 / pp3 @ d8192`: `23.16 / 62.05` vs `23.06 / 61.09`.
  - `tg128 @ d16384`: `KG_QSA_DEC=0` `45.13 / 45.09` (`45.11`) vs `KG_QSA_DEC=1` **`45.19 / 45.22`** (`45.21`, `+0.2 %`).
- Why neutral: `0049` (`nbatch_K=64`, 17.9 KB smem -> 2 blocks/SM on K40m) had already brought stock `flash_attn_tile` down
  from `97 us` to `~69 us`, matching `kepler_qsa_dec_v2` (`68.84 us` K40m / `69.39 us` K40c). Also note `tg128 @ d8192`
  jumped from `42.85` (0050) to **`47.82 t/s`** after `0056..0066` (within `-2.1 %` of `d0` `48.88`!). Reverted cleanly.

### Negative KLD gates: SER weak-expert skip & Stage 3 6-bit/5-bit dense (`q6r`/`q5r`) (PLAN items 19, 25, Stage 3, 2026-12-18)
- Tested against exact `0065` `q8_0` baseline (`/tmp/kld_base_0065.bin`, `KG_TARGET_SKETCH=0 KG_BF16_GEMV=0`, baseline
  reproducibility `Mean KLD = 0.000002`, `Mean PPL = 1.6109`, `Same top-1 = 100.000 %`):
- **SER (`KG_SER_THRESH` in `kepler_router_f16_topk8`, skipping `p_i < t * p_top1` via `id = -1`):**
  - `t=0.05`: `PPL 1.6339`, `Mean KLD 0.005605`, `Same top-1 98.41 %`
  - `t=0.10`: `PPL 1.7255`, `Mean KLD 0.035530`, `Max KLD 2.23`, `Same top-1 95.24 %`; `tg128` `48.70 -> 48.69` (`+0.0 %`)
  - `t=0.15`: `PPL 1.7011`, `Mean KLD 0.066511`, `Same top-1 96.83 %`; `tg128` `49.01` (`+0.6 %`)
  - `t=0.20`: `PPL 1.7889`, `Mean KLD 0.111158`, `Same top-1 90.48 %`; `tg128` `49.08` (`+0.8 %`)
  - `t=0.25 / 0.30`: `Mean KLD 0.1908 / 0.2424` (`Max KLD 5.60`); `tg128` `49.05 / 49.15` (`+0.9 %`)
  - Verdict: **closed** — all 8 active experts carry load; even `< 1 %` speedup costs `0.07-0.24` KLD.
- **Stage 3 6-bit (`[-31..31]`) / 5-bit (`[-15..15]`) on-the-fly dense simulation (`KG_Q6_SIM` in `ggml_cuda_kepler_q8r_prepare`):**
  - `hc_*` only (`359 MB/card` mirrored): 6b/32 `KLD 0.0261` (`PPL 1.700`, `97.6 %`), 6b/128 `KLD 0.0236` (`PPL 1.693`),
    6b/row `KLD 0.0326` (`PPL 1.616`), 5b/32 `KLD 0.0609` (`94.4 %`).
  - Trunk only (no `hc_*`): 6b/128 `KLD 0.0287` (`PPL 1.636`, `95.2 %`).
  - All `q8_0` dense (`1.86 GB`): 6b/32 `KLD 0.0336` (`PPL 1.705`), 6b/128 `KLD 0.0305` (`PPL 1.741`), 6b/row `KLD 0.0926` (`92.9 %`).
  - Verdict: **closed** — every 5/6-bit dense subset exceeds `0.005` KLD by 5-18x. Qwen4's dense trunk & `hc_*` must stay 8-bit;
    all remaining speedups come from **lossless** paths (SAM + 1-step MTP, Stage 4 kernel fusion, Stage 1 Xeon/Gen3/VBIOS).

### Patch 0067: fix `0058` decode_cache prefill staleness & meta `stc_compute` multi-slot safety (2026-12-18)
- Exposed while stress-testing multi-request `llama-server` (`r1` -> `r2`) with variable-length SAM drafts (`n_rs_seq = 3`):
  1. `ggml_new_object: not enough space (needed 889456, available 889088)`: `889088 / 368 = 2416 = 151 * 16` (`compute_headroom = 16` on the 151-tensor recurrent cache meta buffer overflowed under `n_rs_seq = 3`). Bumped `compute_headroom` to `64`.
  2. Multi-request silent corruption under `KG_GRAPH_CACHE=1` (`r2 p2` dropped to `22.2 %` acceptance `48/216`, `r2 edit` turned into `'$$$$$$$$$...'`; `KG_GRAPH_CACHE=0` was 100 % exact across all 6 requests). Isolated via 2x2 split (`CTX` vs `META`):
     - `llama-context.cpp`: `decode_cache[0..3]` survived across a new request's prefill (`ubatch.n_tokens > DECODE_CACHE_MAX`), letting `can_reuse` falsely replay a previous request's graph. Fixed by calling `reset_decode_cache(/*drop_sched =*/ false)` on prefill ubatches (keeps `slot.sched` buffers allocated -> 0 VRAM churn).
     - `ggml-backend-meta.cpp`: `cg.buf_refs` only recorded 1 slot per buffer, allowing other active `stc_compute` slots referenced by `nodes`/`src`/`view_src` to be LRU-evicted without invalidating `cg`, and `init_tensor` left duplicate mappings in older slots when `buf_compute_meta` reused `ggml_tensor*` addresses. Fixed by tracking a full bitmask of every `(buf, slot)` across `leafs`/`nodes`/`src`/`view_src` in `cg.buf_refs`, forbidding `next_slot` from resetting active slots, and evicting duplicate host pointers on `init_tensor` with epoch bump.
- Verification: `r1` and `r2` `p2`/`edit` 100 % byte-identical MD5 under `KG_GRAPH_CACHE=1`; zero crashes, zero corruption.

### Patch 0068: zero-GPU-cost Suffix Automaton (`SAM`) + 1-step MTP hybrid (`KG_MTP_SAM=1` default ON, 2026-12-18)
- Added online flat C++ Suffix Automaton (`kg_sam_drafter`, `MAX_WIN = 32768`, `< 0.03 ms` CPU) inside `common_speculative_impl_draft_mtp` (`common/speculative.cpp`), with `prev_end_pos` (so fresh tail insertions never shadow earlier prompt matches) and cursor lock-on. Configurable via `KG_MTP_SAM=0` (disables) and `KG_MTP_SAM_MIN` (default `12`: `p >= 12 -> n=1`, `p >= 14 -> n=2`, `p >= 16` or lock-on `-> n=3`, strictly `<= 3` for `0058` graph cache).
- Sized `cparams.n_rs_seq` (`common/common.cpp`) and `common_speculative_n_max` (`common/speculative.cpp`) to `>= 3` when `draft-mtp` + SAM are active, plus a runtime `llama_n_rs_seq(ctx_tgt)` clamp so recurrent GDN `rs_replay` always rolls back 3-token SAM drafts cleanly.
- **Verification (2x K40, tensor 50/50, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `KG_MTP_SKETCH=1`):**
  - **Verbatim 512-token Python code edit (`/v1/chat/completions`, `temp=0`, `r1` + `r2`):**
    - `SAM=0`: `r1 66.92 t/s`, `r2 68.03 t/s` (`7511 ms`, `253/257 = 98.4 %`, `md5=41d0ba96f9d1`).
    - **`SAM=1` (`SAM_MIN=12`):** `r1 72.14 t/s`, **`r2 75.63 t/s` (`+11.2 %`, `6757 ms`, `327/332 = 98.5 %`, 100 % byte-identical `md5=41d0ba96f9d1`)**, **peak 3-second window `tg_3s = 85.15 t/s`!**
  - **Fresh chat prompts (`srvhash.sh` 3x3 warm `r2+r3`):** `p1` `59.75 ->` **`59.94 t/s`** (`107/148`), `p2` `60.75 ->` **`61.15 t/s`** (`112/142`), `p3` `63.78 -> 62.45 t/s` (`116/140`, identical `116` accepted). Note: lower threshold `p_min=9` false-triggered on `p3`'s repeated `assert parse_iso8601("` test lines (`61.01 t/s`); `SAM_MIN=12` eliminated those misses while improving `edit` to `75.63 t/s` (`tg_3s = 85.15 t/s`).
  - **CLI MTP (`mtprun.sh`):** `p1` (`5241ffc4...`), `p2` (`86b6fea4...`), `edit` (`ac3fdc0a...`) 100 % byte-identical MD5.

### Neutral: Idle-SMX L2 prefetch of `hc_down_inject` during 80 AR spins (PLAN item 7, 2026-12-18)
- Extended `kg_ar_hc_post_rms_norm_f32` + `allreduce.cuh` (`n_ar` explicit AR block count) + `fusion.cu` (forward peek to `MUL_MAT` consuming `mul`) so 12 idle SMXs prefetch `hc_down_inject` (2.26 MB in-place `q8r`, 128 B L2-line stride) while CTA 0 spins on the PCIe AR flags. All 6 instantiations `REG:40/64 STACK:0 LOCAL:0`.
- Alternating `llama-bench tg128` (`r=3`, tensor 50/50, `0068` base):
  - `KB=0` (off): `48.74 / 48.60` (mean **`48.67 t/s`**)
  - `prefetch.global.L2` (`MODE=1`): 768 KB `48.44`, 960 KB `48.71 / 48.56` (`48.63`), 1152 KB `48.51`, 960 KB `DELAY=500` `48.46`
  - `ld.global.ca` (`MODE=2`, 960 KB): `48.63 / 48.80` (mean `48.72`, `+0.10 %` noise)
- Why neutral: `hc_down_inject` is only `2.26 MB` (`~11 us`), so warming `960 KB` saves `<= 1.5 us`, cancelled by 12-CTA launch & DRAM contention with `residual`/`gamma` reads; prefetching `attn_qkv_gate` (`13.4 MB`) is impossible because `4.5 MB` of `hc_down_inject + hc_up` immediately evicts the `1.5 MB` L2. Reverted cleanly.

### Patch 0069: fuse QSA `build_qsa_sel` 11-launch kpool update cluster into 1 kernel (Stage 4 Island #3a, 2026-12-18)
- Fresh `0068` kernel profile (`/tmp/kprof_0068.txt`, 1040 launches/tok/card) exposed `build_qsa_sel` (`src/models/qwen4exp.cpp:1022-1049`) emitting 25 graph nodes / 13 compute ops (`FILL(0)` -> `CONCAT` -> `SET_ROWS(k_raw)` -> `GET_ROWS(new_pool_flat)` -> `CONT` -> 3×`ADD` -> `SCALE(0.25)` -> `RMS_NORM` -> `MUL(gamma)` -> `ROPE` -> `SET_ROWS(pooled_new)`) on tiny `idx_dim = 128` vectors across all 10 QSA layers + 1 MTP `blk.40` layer on both GPUs.
- Added `kepler_qsa_kpool_update_f32_f16<IDX_DIM, KPOOL>` in `rope.cu` / `rope.cuh` + `ggml_cuda_try_fuse_qsa_kpool` in `fusion.cu` (`KG_QSA_KPOOL_FUSE=1` default ON, `0` disables; `KG_QSA_KPOOL_DEBUG=1` logs hits): single 128-thread CTA (`1` block, `REG:32 STACK:0 SHARED:528 LOCAL:0`) scatters `k_raw` + zero pooled half into `idx_k_cache`, `__syncthreads()`, then loops `p = 0..n_new-1` doing exact F16-rounded gather, sum, `0.25f` scale, 4-warp RMSNorm + `gamma`, exact M-RoPE (`rope_mrope_pos_idx` + `rope_yarn<true>`), and F16 scatter into `pooled`. Fires on 10/10 QSA target layers + 1/1 MTP layer on both GPUs (`-110` launches/step, 0 MB extra VRAM).
- **Verification & A/B (`KG_QSA_KPOOL_FUSE=0` vs `1`, tensor 50/50, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `KG_XR=0`, `KG_MTP_SKETCH=1`):**
  - **`llama-bench tg128` (alternating 2×3):**
    - `d0`: `48.93 / 48.54` (`48.74` mean) -> **`49.58 / 49.64`** (**`49.61 t/s`**, **`+1.79 %`**)
    - `d8192`: `46.75 / 46.71` (`46.73` mean) -> **`47.28 / 47.56`** (**`47.42 t/s`**, **`+1.48 %`**)
  - **CLI MTP (`mtprun.sh`, 100 % byte-identical MD5):**
    - `p1` (hash table): `59.720 ->` **`60.685 t/s` (`+1.62 %`)**, `117` accepted, `md5=534c34c71bf2945b6eb616c5af50be59`
    - `p2` (Python LRU): `60.287 ->` **`62.884 t/s` (`+4.31 %`)**, `122` accepted, `md5=387bf7e809a729b2c3d3728e7153dd1d`
  - **`llama-server` plain (no MTP, warm `r2+r3` mean):** **`53.21 t/s`** (r2 `52.48/53.25/53.24`, r3 `53.19/53.15/53.22`, **`+2.35 %`** over 0068's `51.99`).
  - **`llama-server` MTP `n-max 1` + SAM (`srvhash.sh` 3×3, warm `r2+r3`):**
    - `FUSE=0`: `p1 59.87`, `p2 61.13`, `p3 62.36` -> mean `61.12 t/s` (`148/107, 142/112, 140/116`)
    - **`FUSE=1`:** `p1 60.89` (`+1.70 %`), `p2 61.95` (`+1.34 %`), `p3 63.38` (`+1.64 %`) -> **mean `62.07 t/s` (`+1.56 %`)**, identical `148/107, 142/112, 140/116` on all 9/9 requests!

### Closed Stage 4 micro-experiments between 0069 and 0070 (2026-12-18)
- **Neutral — `hc_up + hc_pre` `add_alloc_dep` (`KG_HC_FUSE_DEPS=1`):** diagnosed all 18/80 `hc_up_pre` fusion misses (`gallocr` reused `mm->src[1]` 1 KB `x` for `pre`). Adding `add_alloc_dep(mm->src[1], pre)` dropped overlap misses `66 -> 0`, but end-to-end was flat/mixed (`tg128` `49.80 -> 49.68` [-0.24 %], `p1` `60.67 -> 60.84` [+0.28 %], `p2` `61.71 -> 61.67`, `p3` `63.24 -> 61.31`). Reverted cleanly.
- **Negative — Folding `ssm_conv_state`/`ssm_conv_hist` into `gated_delta_net_kepler_cuda` (`KG_GDN_CONV_FUSE=1`):** scalar-register `gdn_conv1d_silu_scalar` + `s_q[4][128]/s_k[4][128]/s_v[4][16]` smem + `conv_cnt` last-CTA writeback + `HOIST_BA` (`REG:54..80 STACK:0 LOCAL:0`, `SHARED:4226..4354`, 30/30 hits on plain decode). Alternating `tg128`: `CONV=0` `49.65 t/s` vs `CONV=1` `49.27 / 49.43 / 49.49 t/s` (`-0.3..-0.7 %`). Why: 16x redundant `conv1d + expf` across CTAs sharing `iq1` (SFU-bound) + `__threadfence()` + `atomicAdd(conv_cnt)` + 4.35 KB smem before `curr_state` load costs more than the standalone `11.8 us` `ssm_conv_state_f32` kernel. Reverted cleanly.
- **Mixed — Low-register `gated_delta_net_kepler_cuda` (`KG_GDN_OPT=1/2/3`, streaming `q_t` + early `state` writeback + `__ldg`, `STACK:0`):** `kprof` K40m (`ctx=0`) `40.69 us` (`REG:100`) -> `OPT=3` `36.87 us` (`REG:84`), `OPT=1` `37.42 us` (`REG:72`), `OPT=2` `34.33 us` (`REG:56`, `-6.36 us`). Plain `tg128` crossed 50 t/s (`49.66 -> 50.02 t/s`, peak `50.11`, `+0.72 %`, byte-identical), but `srvhash.sh` MTP `n-max 1` (`OPT=1`) regressed `61.97 -> 61.82 t/s` (`-0.24 %`) because sequential `q_t` streaming serializes `gdn_rms_norm_scale(q_t)` on the `n_tokens=2` replay loop. Reverted cleanly.

### Patch 0070: fuse sibling `K=2048` `q8r`/`q5_q8r` GEMVs sharing `x` (`kepler_gemv_q8r_multi`, -52 launches/step, 2026-12-18)
- Added `kepler_gemv_q8r_multi<NW,RB,MINB,NC>` and `kepler_gemv_q8r_t2_multi<NW,RPW,RB,MINB,NC,PF>` in `kepler-gemv.cu`/`kepler-gemv.cuh` with pure scalar `kg_multi_args` (`W0/W1/W2`, `y0/y1/y2`, `nr0..2`, `ng0..2`, `sy0..2` — avoiding local-stack spills from runtime struct-array indexing) + `graph_optimize` sibling grouping (lookahead 96) and `ggml_cuda_try_fuse_kepler_q8r_multi` in `fusion.cu` (`KG_Q8R_MULTI=1` default ON, `0` disables; `KG_Q8R_MULTI_DEBUG=1` logs hits).
- Fires on **all 41/41 groups per GPU**: 30 GDN layers (`linear_attn_qkvz [6144] + beta_alpha [32]`) + 10 QSA + 1 MTP layer (`Qcur_full [4096] + Vcur [256] + Kcur [256]`) = **`-52` kernel launches/step** (0 MB extra VRAM).
- **Critical K40m register fix:** initial version compiled `kepler_gemv_q8r_multi<2,2,8,1>` to `REG:74` (rounding to 80 -> `14 -> 12` blocks/SM on K40m `sm_35`, cancelling K40c's `-0.44 ms/tok` win). Specializing `NB=64` (single pass, no loop) and deferring `row0/nrows/y_base/s_y_tok` recomputation until after `__syncthreads()` dropped registers to **`REG:61`** (`16` blocks/SM max HW occupancy on K40m — higher than stock `kepler_gemv_q8r<2,2,8,1>`'s `REG:72` = 14 blocks/SM!), `<2,4,8,1>` `102 -> REG:79`, `<2,2,8,2>` `105 -> REG:96`; all 6 instantiations **`STACK:0 LOCAL:0`**.
- **Verification & A/B (`KG_Q8R_MULTI=0` vs `1`, tensor 50/50, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `KG_XR=0`, `KG_MTP_SKETCH=1`):**
  - **`llama-bench tg128` (`d0`, alternating 2×3):** `49.70 / 49.60` (`49.65` mean) -> **`50.27 / 50.25`** (**`50.26 t/s`**, **`+1.23 %` — first time `llama-bench tg128` crosses 50 t/s!**).
  - **`llama-bench pp3 / pp4` (`r=3`):** `pp3` `88.34 ->` **`88.98 t/s`** (`33.71 ms`, `+0.72 %`); `pp4` `98.64 ->` **`100.27 t/s`** (`39.89 ms`, **`+1.65 %` — first time `pp4` crosses 100 t/s!**).
  - **`llama-server` plain (no MTP, `--cache-ram 0`, warm `r2+r3` mean):** `52.95` (`53.04/53.18/53.00/53.18/52.20/53.10`) -> **`53.71 t/s`** (`53.42/53.85/53.60/53.83/53.82/53.71`, **`+1.43 %`**, peak **`53.85 t/s`**).
  - **CLI MTP (`mtprun.sh`):** `p2` `64.038 ->` **`64.223 t/s`** (`+0.29 %`, 100 % byte-identical `md5=0dc2d21a91e41eea477d26b4d32165a9`, `124` accept); `p1` had a benign 1-ULP tie shift (`117 -> 115` accept) because `beta_alpha` (`32 < 256` rows) runs `t2_multi` instead of non-`t2` `q8r` at `nt=2` on K40m.
  - **`llama-server` MTP `n-max 1` + SAM (`srvhash.sh` 3×3, warm `r2+r3`):** `p2` (identical `142/112` draft/accept) `61.63 ->` **`61.94 t/s` (`+0.50 %`)**; overall `61.72 -> 61.68 t/s` (neutral at `nt=2` due to `p1`/`p3` 1-ULP tie shift `148->147`, `140/116->138/118`).

### PLE resident in RAM vs on-demand mmap (2026-12-21, 0070, Xeon + 16 GB)
- `--load-mode none` alone does NOT load the 10.7 GiB `per_layer_token_embd`: upstream lazy mode (`--lazy-mode auto`) keeps any
  such tensor > 4 GiB on demand-read mmap. Needs `--load-mode none --lazy-mode off`.
- `bench/ple_ram.sh` (server MTP, `-c 32768`, runs off / auto / off), identical output hashes and draft counts everywhere:
  - first pass over new text: auto 59.10 / 62.99 / 63.75 t/s, off 60.14 / 64.28 / 65.36 (2nd off run, +1.8..2.5 %) and
    58.97 / 63.47 / 64.47 (1st off run, 368 MiB pushed to swap, -0.2..+1.1 %);
  - warm passes: equal within 0.3 %. Disk reads in the first pass with mmap are only 14-27 MiB per request.
- Cost: RSS 13.4-13.9 GB, MemAvailable 1.7-2.0 GB after 9 requests and still falling (the prompt cache `--cache-ram`
  defaults to 8 GiB), 45-397 MiB in swap. With mmap the same RAM holds the hot pages as evictable page cache.
- Verdict: do not use `--lazy-mode off` for the 32k server on 16 GB. Owner decision: PLE stays on
  mmap, RAM is kept for context and the prompt cache.

### TMU int8 decode and BC4 (`bench/tmuq8.cu`, both cards, 2026-12-21)
- **BC4: closed.** `cudaMallocArray` with SignedBlockCompressed4 returns `invalid argument` on both cards (driver API 11.4).
- Normalized char4 fetch is exact: `f == c/127` for all 256 values (-128 -> -1) and `f*127 == c` for all c > -128.
- Speed: **inconclusive.** tex vs `__ldg` + 0x4B000000: K40m +0.5 % (NC=1), +6 % (NC=2), +3.6 % (NC=4); K40c -1.2 / -0.3 /
  +0.7 %. But the test kernel reaches only ~87 GB/s at NC=1 (production q8r: 190-215), so decode is not its bottleneck.
  Needs the fetch inside the production q8r kernel. (The tool printed GB/s 1000x too small; fixed.)

### Prompt reuse: deferred MTP rows and decode graph cache (2026-12-21)
- Suspected from reading: `add_deferred()` checks only the first deferred row, so a rewind into the deferred rows could put
  stale tokens into the draft KV. **Not reachable with this model:** the recurrent memory holds one position
  (`pos_min == pos_max`), every rewind restores a checkpoint from before the deferred rows, and the existing check drops
  them. `bench/reuse_test.py`: 0 failures of 32, with `KG_GRAPH_CACHE=1` and `0`.
- Suspected: the decode graph cache is not reset by a 1-4 token prompt tail (0067 resets it only above 4 tokens).
  `bench/tail_run.sh`, 32 short-tail cases with MTP: cache on and off differ from a plain-decode reference in the same 8
  cases, and repeats agree inside each variant -> no sign of stale graphs.

### Patch 0071: read barrier in the fused AllReduce + hc_post + norm kernel (multi-token race, 2026-12-21)
- **Symptom:** identical requests (fixed prompt, 1 token, temperature 0, no prompt cache) sometimes returned different
  logprobs, shifts up to ~2. `bench/det_test.py`, `det3_test.py`.
- **Cause:** `kg_ar_hc_post_rms_norm_f32` (0046/0060) and its non-AR twin run one block per token, and a block writes its
  outputs as soon as its *own* reads are done. gallocr puts the outputs over `x` in ~2/3 of the calls, so with 2-4 tokens
  a block can overwrite rows that another block has not read yet. Exposed by the code: the last 1-4 prompt
  tokens (seen) and MTP/SAM verification (not seen, below). Single-token decode has one block and is safe.
- **Fix:** if the outputs alias another token's inputs, all blocks wait on a third device counter until every block has
  read. The non-AR variant has no counter and runs unfused in that case. `KG_HC_BARRIER=0` = old behaviour (A/B only).
- **Check** (`bench/det4_run.sh`, 6 alternating server runs x 600 requests): without the barrier 3 / 21 / 1 deviating
  requests (**25 of 1800**), with it **0 of 1800**. The rate without it varies a lot between runs, so a short clean run
  proves nothing. Still open: with the barrier the first 4 requests after a server start differ by <= 0.0016, the
  same way in all 3 runs (deterministic, cause not checked).
- **With MTP + SAM on the race was not seen** (`bench/mtpdet_run.sh`, 6 prompts x 50 x 64 tokens, off / on / off / on): tokens and
  draft counts identical in all 1200 requests; without the barrier logprobs identical too. With it 6 of 300 requests, all
  in the first two rounds and the same 6 in both runs, differ by 0.0001. Guess, not checked: right after the start the
  non-AR variant is hit, which now runs unfused and rounds differently.
- **Speed: no measurable cost** (`bench/spd71.sh`, order 0 1 1 0). Server MTP warm p1 / p2 / p3: 62.57-62.76 /
  64.65-64.73 / 65.96-66.00 off, 62.57-62.76 / 64.61-64.72 / 65.95-66.05 on, identical output hashes and draft counts.
  llama-bench off / on: pp3 91.58, 91.93 / 91.74, 91.74; pp4 101.04, 100.83 / 100.87, 100.87; tg128 52.11, 52.14 /
  52.16, 52.17. (tg128 is below the 53.57 of the same day's baseline in both variants, cause not checked.)
- **Earlier results:** from 0046 to 0070 any run with 2-4 token batches could contain such deviations, so a single output
  difference in an A/B is weak evidence. KLD numbers taken with <= 4 token batches should be re-run.

### q8r_exact (WIP, not merged, 2026-12-21): negative
- 5 kernels in `kepler-gemv.cu` (`patches/wip-0071-q8r-exact.diff`; the number is only the file's old name, patch 0071 is
  the barrier above). Alternating A/B on the Xeon, off -> on: tg128 53.57 -> 53.09 (-0.9 %), pp512 256.3 -> 256.0, CLI MTP
  mean 62.78 -> 62.23 (-0.9 %), server MTP 64.65 -> 64.37 (-0.4 %), server plain 54.87 -> 54.41 (-0.8 %).
- The microbench gain (230.8 vs 200 GB/s, NC=1, K40m) did not survive end to end. Dropped from the rig tree; the diff
  and `tools/q8r-exact-mask.py` (per-kernel bit mask) stay for a possible retry.

### Chain-tuned MTP heads v3 / v5 (2026-12-22, 0071): no gain at today's verify cost
- `zjj1993/Qwen4-35B-A3B-MTP-ChainTuned`, Q8_0 sidecars grafted over `blk.40` (27 non-expert tensors, `bench/mtp-graft.cpp`).
  `bench/head_run.sh`: server, 6 prompts (2 Russian) x 256 tokens, warm second round. gate = `KG_MTP_P_NEXT`.

  | n-max / gate | stock | v3 | v5 | tok/round (stock / v3) | ms/round |
  |---|---|---|---|---|---|
  | 1 | **64.83, 64.91** | 64.73 | 64.63 | 1.77 / 1.77 | 27.3 |
  | 2 | 58.89 | 60.67 | 60.43 | 2.14 / 2.22 | 36.5 |
  | 3 | 49.54 | 53.58 | 53.49 | 2.27 / 2.48 | 46 |
  | 2 / 0.7 | - | 62.90 | 62.63 | - / 2.10 | 33.5 |
  | 2 / 0.9 | 61.76 | 63.51 | 63.45 | 1.97 / 2.01 | 31.7 |
  | 3 / 0.9 | - | 60.13 | - | - / 2.08 | 34.5 |
- The tuned heads do help later steps (n-max 2 +3 %, n-max 3 +8 %, Russian prompts too), but much less than the card's
  numbers, and step 1 is not better. They were tuned on the original model, ours is abliterated; not checked if that is why.
- **Break-even:** with v3 the 2nd draft adds 0.45 tokens for 9.2 ms. It pays only below ~6.9 ms (0.45 / 1.77 x 27.3), the 3rd
  (+0.26 tokens) only below ~4 ms. So: first a cheaper 2nd draft + verify token, then v3 again.
- The gate costs extra: at 0.9 the 0.38 extra drafts take 4.4 ms, ~0.9 ms more than the ungated cost predicts.
- **Retest on 0073** (one warm run each, t/s | tok/round | ms/round): stock n-max 1 **66.03** | 1.77 | 26.8; v3 n-max 2: no gate
  61.43 | 2.22 | 36.1, gate 0.9 **64.49** | 2.01 | 31.2, gate 0.95 64.16 | 1.98 | 30.8; v3 n-max 3 gate 0.95 62.00 | 2.03 | 32.7.
  The gap is down to 2.3 %. At gate 0.9 the +0.24 tokens cost 4.4 ms and pay below ~3.6 ms, so ~0.8 ms per round is missing.

### First kernel profile with the deferred AllReduce (kprof3 fixed, 0071, 2026-12-22)
- **Fix:** kprof3 waited for events every 256 launches; the card it waited for spun in an AllReduce whose other half was not
  launched yet. Now finished events are polled, the blocking drain runs only at exit. `bench/prof_run.sh`, `bench/proftop.py`
  (difference of two run lengths). Graphs off, so launch gaps differ from production; AllReduce times include waiting.
- Kernel time per round, ms (K40m / K40c). n-max 1 = 2-token verify, n-max 2 = 3-token verify:

  | | plain (1 tok) | n-max 1 | n-max 2 |
  |---|---|---|---|
  | target | 21.1 / 19.6 | 26.6 / 25.3 | 33.4 / 32.2 |
  | draft | - | 2.0 / 1.6 | 3.4 / 2.7 |
- Target at n-max 1 on the K40m: dense q8r ~10.5, experts (iq4_xs + q4_K) 5.9, AllReduce + hc_post + norm 3.2,
  GDN 1.5, router 1.2, get_rows 0.7, lm_head sketch 0.5.
- **The 3rd token costs +6.8 ms in the target:** dense q8r ~2.6, experts 2.4, AllReduce + hc_post 1.0, sketch 0.3, sparse FA 0.2;
  the 2nd draft step +1.4.
- Found: the draft pass runs `dequantize_block_q5_K` on a whole tensor in ~70 % of the rounds, ~0.29 ms per round on each card.

### KLD on 6138 tokens: 0061 is clean, 0062 was not (2026-12-22, 0071)
- `bench/kld_run.sh`: 6 chunks of 2048 (English, Russian, code), second half scored, plus one chunk of 10240 (Russian). Base =
  same model with the lossy paths off, `-ub 1`. A repeat gives KLD 0.000000 / top-1 100 %, so differences are real.

  | variant | KLD | PPL (base 4.164-4.167) | same top-1 |
  |---|---|---|---|
  | exact, only `-ub 2` / `-ub 512` (noise floor) | 0.0028 / 0.0023 | 4.169 / 4.166 | 98.3 / 98.8 % |
  | 0061 router F16 | 0.0026 | 4.169 | 98.7 % |
  | **0062 target sketch** | **0.094** | **4.689** | 99.2 % |
  | both (old default), depth 5-10k | 0.117 | 9.58 vs 7.92 | 97.6 % |
  | FP16 AllReduce wire (`KG_AR_FMT=1`) | 0.0045 | 4.169 | 97.8 % |
- The old gate for 0061 / 0062 had scored 126 tokens of README.md. Use the texts above from now on.
- `KG_Q8R_MULTI` is bit-exact at one token. `KG_HC_BARRIER=0` vs 1 at `-ub 2`: no visible difference in the averages.

### Patch 0072: candidate choice of the target lm_head sketch (2026-12-22)
- **Cause of the 0062 loss:** each of the 30 blocks rescored the best 16 rows of a *contiguous* id range. BPE ids are sorted by
  frequency, the likely tokens sit in the first ranges, and most of them kept their rough 2-bit logit.
- **Fix:** rows dealt out in chunks of 32 (`KG_TSK_IL`), 64 candidates per block (`KG_TSK_T`), unbiased row scale (`KG_TSK_UB`).
  TV = total variation distance after top-k 40, the chance that a top-k sampler draws another token (`KG_KLD_TOPK=40`, 0074).

  | sketch | KLD | same top-1 | TV top-k 40 | tg128 (2 runs) |
  |---|---|---|---|---|
  | 0062 | 0.093 | 99.23 % | 0.0176 | 52.08, 51.96 |
  | interleaved, 16 / 32 / 64 (old scale) | 0.041 / 0.026 / 0.016 | 99.84 / 99.94 / 99.98 % | - / - / 0.0008 | |
  | **interleaved, 64, unbiased (default)** | 0.018 | **100 %** | **0.0009** | 51.95, 51.83 |
  | same, 32 | 0.028 | 99.98 % | 0.0017 | |
  | same, 128 / 256 | 0.012 / 0.009 | 100 % | | 51.4-51.5 / 50.6-50.9 |
  | off (exact) | 0 | 100 % | 0.00001 | 49.32 |
  | exact, `-ub 2` (noise floor) | 0.0024 | 98.97 % | 0.0121 | |
- What is left is in the tail: with top-k it is ~14x below the noise of a different batch size. Sampling the full vocabulary
  (top-k 0, no min-p / top-p) still sees a slightly heavy tail -> `KG_TARGET_SKETCH=0` for that.

### Patch 0073: q8r path for the MTP eh_proj with 3-4 tokens (2026-12-22): +2 %
- Found with the new profile. eh_proj gets 4 columns per token = 12 at 3 tokens; the q8r path stopped at 8, so the draft pass
  dequantised the whole matrix for a cuBLAS GEMM in ~70 % of the rounds. Limit raised to 16 for K = 4096 (`KG_EH_WIDE`).
- Server MTP n-max 1, 6 prompts, warm (off / on / on / off): 64.83 / **66.20 / 66.12** / 64.90 t/s, 27.35 -> 26.8 ms per round, all
  prompts faster, same output hashes.

### Negative: FP16 AllReduce wire with MTP (`KG_AR_FMT=1`, 2026-12-22)
- On top of 0073: 66.37, 66.37 vs 66.20, 66.12 t/s (+0.3 %), KLD 0.0045 vs a noise floor of ~0.0025. Stays off.

### Negative: shared experts read once, x kept in registers (`bench/moepx.cu`, 2026-12-22)
- iq4_xs GLU, 256 experts x [2048 x 256], 8 experts per token. One 64-thread block covers all of K, holds its x in registers for
  every row it walks and unpacks a weight once for both tokens. Outputs match the production kernel to ~1e-7 relative.
- us per launch, K40m / K40c, best grid of each:

  | case | production | x in registers |
  |---|---|---|
  | 1 token | 52.8 / 45.8 | **44.6 / 43.2** |
  | 2 tokens, all 8 shared, kernel only for shared | 97.6 / 82.2 | **59.5 / 52.9** |
  | 2 tokens, 0 shared, one kernel for both cases | 97.6 / 82.2 | 105.3 / 86.1 |
  | 2 tokens, 3 shared | 97.6 / 82.3 | 93.4 / 77.7 |
  | 2 tokens, 4 shared | 97.6 / 82.4 | 88.4 / 74.3 |
  | 2 tokens, 3 / 4 shared, two launches (single, shared) | 97.6 / 82.4 | 96.8 / 94.2 on K40m, 87.0 / 86.4 on K40c |
- **Why:** the fully shared case is 36-39 % faster, but we share 3-4 of 8. The 2-token path needs 113 registers against 82, so
  fewer blocks fit on an SMX and the single experts in the same kernel pay for it. In two launches the few shared experts
  do not fill the card.
- At 3-4 shared it saves ~6.5 us x 24 layers = ~0.16 ms per round (0.6 %), before any end-to-end loss like the one of `KG_XR`.
  Not integrated. q4_K GLU and down were not measured.
- Left open: the 1-token kernel (-16 % / -6 %) would help plain decoding only, ~0.2 ms per token at best.
- Grid size matters: at 8 experts x 16 blocks = 128 blocks on 120 slots the last 8 run alone (74 us against 62 us at grid 15).

### Negative: texture fetch in the dense q8r kernel (`bench/q8tex.cu`, 2026-12-22)
- Follow-up to `bench/tmuq8.cu`: `tex1Dfetch<float4>` (normalized char4) inside a copy of `kepler_gemv_q8r_t2`. "Loads only" keeps
  the loads and drops decode + FMA, so it bounds any faster decode with this layout. us, K40m / K40c; outputs agree to ~2e-7.

  | shape, tokens, <NW, RPW, MINB> | LDG + PRMT (production decode) | texture | loads only |
  |---|---|---|---|
  | 6144 x 2048, 2, <4, 8, 6> (production) | **69.8 / 71.4** | 75.8 / 78.2 | 58.2 / 59.1 |
  | 2048 x 4096, 2, <8, 8, 3> (production) | **49.3 / 49.9** | 54.3 / 55.5 | 43.3 / 43.6 |
  | 6144 x 2048, 1, <4, 8, 6> | 65.0 / 65.8 | 65.1 / 66.1 | 57.4 / 58.2 |
  | 2048 x 4096, 1, <8, 8, 3> | 47.8 / 48.4 | 45.4 / 46.6 | 41.0 / 41.8 |
- 8-10 % slower in both 2-token production configs. It wins (+5-8 %) mostly in configs with fewer blocks, which are slower anyway.
- **What is left in the dense decode:** at 2 tokens even a free decode + FMA would give 14-21 % on these shapes.

### dense_i8 (one scale per row): speed of the kernel (`bench/q8tex.cu`, M = 3, 2026-12-22)
- Same kernel without the block scales, rows of K bytes, row scale applied after the reduction. 2 tokens, production configs,
  us K40m / K40c: 6144 x 2048 69.9 / 71.2 -> **66.9 / 67.9 (+4.5 / +4.9 %)**, 2048 x 4096 49.5 / 50.0 -> **47.4 / 47.9
  (+4.3 / +4.4 %)**, 260 x 8192 22.8 / 22.5 -> **20.5 / 20.7 (+11.7 / +9.1 %)**. 1 token: +3.3 to +6.4 %.
- Estimate: ~10.5 ms of dense time per MTP round on the K40m -> ~0.45 ms (1.7 %).
- Quality without BF16 (`bench/fake-i8r.diff`, `bench/i8r_kld.sh`): all 2.2 GB per card of Q8_0 dense weights requantized at load,
  6138 tokens, exact lm_head, reference = our Q8_0 model:

  | one scale per | KLD | same top-1 | TV top-k 40 | PPL ratio |
  |---|---|---|---|---|
  | 32 (today, repeat run) | 0 | 100 % | 0.00001 | 1.0003 |
  | row | 0.0166 | 95.8 % | 0.0383 | 1.0059 +- 0.0029 |
  | 256 | 0.0133 | 96.0 % | 0.0350 | 1.0011 +- 0.0026 |
  | 128 | 0.0122 | 96.1 % | 0.0334 | 1.0015 +- 0.0024 |
  | noise floor (`-ub 2`) | 0.0024 | 99.0 % | 0.0121 | |
- **This is the distance to Q8_0, not the damage:** Q8_0 has its own rounding error against BF16, which this test cannot see. Even
  128-weight groups move the output almost as much as rows do. The real gate needs a reference with BF16 dense weights.
- **Against BF16 dense weights** (`bench/st_extract.py`, `st_index.py`, `dense-graft.cpp`, `i8r_ref.sh`; everything else equal, exact
  lm_head). The mapping is proven: requantizing from BF16 reproduces 100 % of the blocks of our 412 Q8_0 weights.

  | dense weights | KLD | same top-1 | TV top-k 40 | PPL ratio |
  |---|---|---|---|---|
  | BF16, repeat | 0 | 100 % | 0.00001 | 1.0005 |
  | **Q8_0 (ours)** | **0.0108** | 96.4 % | 0.0319 | 0.9986 +- 0.0023 |
  | one scale per 256 | 0.0143 | 96.1 % | 0.0354 | 0.9996 +- 0.0026 |
  | one scale per 512 | 0.0149 | 96.0 % | 0.0366 | 1.0019 +- 0.0027 |
  | one scale per row | 0.0167 | 96.1 % | 0.0392 | 0.9999 +- 0.0030 |
- The errors do not add up: one scale per row only on the HC, the wide attention, or the small matrices gives 0.0123 / 0.0126 /
  0.0106 against Q8_0, all together 0.0166. Any small weight change costs ~0.01 here.
- **Decision: not integrated.** KLD against BF16 grows by ~55 % (row), PPL does not move. One scale per 512 weights read per warp was
  even slower than today (-1 to -4 %: the load sits right before the barrier). The gain is available without loss, see 0075.

### Patch 0075: twice the blocks per SMX on the K40c for the persistent dense kernels (2026-12-22)
- The grid was capped at MINB blocks per SMX, sized for the 64K registers of the K40m; the K40c has 128K. Microbench (`OCC=12`
  in `bench/q8tex.cu`): 6144 x 2048 at 2 tokens 71.3 -> 63.9 us, 2048 x 4096 49.9 -> 45.6 us (6 instead of 3 blocks).
- llama-bench: pp3 89.9 -> **91.7**, pp4 103.2 -> **104.9 t/s**, tg128 and pp512 unchanged.
- Server, 6 prompts, same texts (old / new / new / old): stock n-max 1 66.11 / 66.23 / 66.15 / 66.11; v3 n-max 2 gate 0.9
  64.45 / **65.20 / 65.09** / 64.42 t/s (31.2 -> 30.9 ms per round). v3 is now 1.5 % behind n-max 1 (2.3 % before).

### Neutral: q8r scale table, persistent 2-column kernel on the K40c (`bench/q8r-scale-table.diff`, 2026-12-22)
- Table: the f16 scales of 8 rows side by side, one LDG.128 per lane instead of 8 LDG.16; same weights, bit-exact. Microbench
  (`bench/q8tex.cu`, M = 5): 6144 x 2048 at 2 tokens 69.8 / 71.2 -> 66.9 / 68.1 us, 2048 x 4096 49.0 / 49.8 -> 48.0 / 48.5.
- In production, us per launch (kprof3): K40m three-matrix kernel 78.9 -> **73.8**; K40c 2-row blocks 81.5 -> **94.7** and 33.0 ->
  39.4 (a 4-byte load for 2 scales does not pay); hc_down and GLU unchanged.
- Server MTP n-max 1, t/s (ms per round), off = 65.8-66.1 (26.8-26.9):

  | variant | t/s | ms/round |
  |---|---|---|
  | table in all dense kernels | 64.24, 64.28 | 27.6 |
  | table only in the persistent kernels (K40m) | 66.14 | 26.8 |
  | + persistent kernel on the K40c at 2 columns | 64.95, 65.02 | 27.1 |
  | + 12 instead of 6 blocks per SMX on the K40c | 65.54, 65.41 | 26.8-26.9 |
  | the last one without the table | 65.19, 65.22 | 26.9-27.0 |
- The persistent K40c kernel sums in another order, so 2 of 6 texts differ and acceptance is 76.1 instead of 77.4 %; compare the
  ms per round. **Not integrated**, except the K40c block limit (0075), which helps at 3-4 columns.
- **Why so little:** the big attention matrices are only ~20 of ~150 dense launches per round (1.6 ms on the K40m), so -5 us
  each is ~0.1 ms. The 0.45 ms estimated for dense_i8 above used all 10.5 ms of dense time and was too high for the same reason.

### IQ4_XS -> Q4_K gate/up experts, speed only (2026-12-22)
- `bench/exps-retype.cpp` requantizes the IQ4_XS expert tensors of a GGUF to Q4_K. The weights come from the IQ4 values, so the
  file is for speed tests only; its quality says nothing about a Q4_K made from BF16.
- 4k context: 26.75 -> **26.2 ms/round (-2 %)**, tg128 53.8 -> 54.2, pp4 104.7 -> 107.9 t/s. Server 66.24 -> 66.40 t/s: the texts
  differ and acceptance is 74.3 instead of 77.4 %, so compare the ms per round.
- VRAM +237 MiB per card at 4k context. At 32k the server aborted after 5 prompts at 12203 of 12206 MiB
  (`cudaGraphInstantiate` out of memory). Cause and fix: next section. With 0076 it survives 40 varied requests at 32k,
  12115 MiB at the end (~90 MiB left).

### Patch 0076: limit the captured CUDA graphs (2026-12-22)
- **Problem:** VRAM of the server grows with the variety of requests. Frozen 0074, unit settings, 32k context, 70 varied
  requests (`bench/memgrow.sh`): 11577 -> 12125 MiB of 12206. No failure in that run, but only ~80 MiB left.
- **Cause:** every captured graph executable takes ~0.7 MiB, ~40 of them per batch shape and card; the count peaked at 325-405.
  The driver does not return the memory of a destroyed graph to the device but reuses it for the next one, so the peak count
  decides. The existing eviction (unused for 10 s) does not bound the peak. A first version that kept a floor of free memory
  was wrong for the same reason: evicting never raises the free memory, so it would end up capturing nothing.
- **Fix:** before a capture, drop the least recently used graphs above `KG_GRAPH_MAX_INST` (default 120, 0 = no limit).
- 40 varied requests, end of run / 6 fixed prompts (same texts in all runs):

  | limit | VRAM MiB | server t/s |
  |---|---|---|
  | none (two runs) | 12122, 12089 | 66.26, 66.27 |
  | 240 | 12022 | - |
  | 160 | 11959 | 65.93 |
  | **120** | **11923** | **66.12** |
  | 80 | - | 65.68 |
- ~260 MiB of growth remain that do not depend on the limit (cause not looked at).

### Q4_K gate/up experts made from BF16, layers 0-23 (2026-12-22)
- `bench/st_exps.py` (stream the BF16 experts), `exps-graft.cpp` (requantize into a GGUF copy), `exps_kld.sh`, `exps_speed.sh`.
  Plain Q4_K without an importance matrix. Squared weight error against BF16: 0.0061 (IQ4_XS as shipped) -> 0.0054 (-13 %).
- **Quality: equal.** Reference = the same model with Q8_0 experts in these layers, 6 chunks of 2048, `-ub 1`, exact lm_head,
  `-sm layer` in all runs (`-sm tensor` asserts when part of the experts is on the CPU):

  | experts | KLD | same top-1 | TV after top-40 | PPL ratio |
  |---|---|---|---|---|
  | IQ4_XS | 0.0198 +- 0.0007 | 95.5 +- 0.3 % | 0.0435 | 0.998 |
  | Q4_K | 0.0196 +- 0.0009 | 95.1 +- 0.3 % | 0.0429 | 0.997 |
- **Speed** at 32k, order A B B A: server 65.56 / 66.21 / 66.33 / 65.74 t/s (**+0.9 %**), 26.95 -> **26.45 ms/round (-1.9 %)**;
  acceptance 77.4 vs 75.2 % because the texts differ. pp3 91.5 -> 93.4, pp4 104.3 -> 108.0, tg128 53.65 -> 54.1, pp512 same.
- **VRAM:** 12126 of 12206 MiB after 70 varied requests at 32k with 0076, no failure, but only 80 MiB left.
- In the case everything is ~0.7 % slower than on the open bench (IQ4_XS 65.6-65.8 vs 66.1); not looked into.

### v3 head with 2 drafts on Q4_K experts (2026-12-22): still behind
- Q4_K model, 4k context, t/s | tok/round | ms/round: stock n-max 1 66.29, 66.23 | 1.75 | 26.45; v3 n-max 1 66.72 | 1.76 | 26.4 (one
  run, within the acceptance noise); v3 n-max 2 gate 0.8 63.74 | 2.09 | 32.7, gate 0.9 64.04, 64.07 | 2.03 | 31.7, gate 0.95 64.72 |
  2.00 | 30.9. At 32k (gate 0.9) 63.85. **2.4-3.4 % behind n-max 1**, no better than on IQ4_XS.

### Patch 0077: pending rows of the GDN replay read in place (2026-12-22): +1.5 %
- Found with a fresh profile (0076): at n-max 1 the target runs 92 `k_get_rows_float` per round and card, 0.65 ms, plain decode
  none. 90 of them are the 3 gathers (k, v, gate/beta) of the pending tokens in each of the 30 GDN layers.
- **Why they existed:** the fused kernel stores the new inputs into the rows it replays. One head runs on 8 CTAs and each k head
  serves 2 v heads, so one CTA could overwrite rows that another one still had to read.
- **Fix:** the last CTA that has read a row stores over it (atomic counters per head and per k head, as in the gated norm at the
  end of the same kernel). With one cell (`-np 1`) the op then gets the cache rows directly. `KG_GDN_PEND_INPLACE=0` = old.
- Server, 6 prompts (off / on / on / off): 65.70 / **66.69 / 66.66** / 65.68 t/s, 27.0 -> **26.6 ms per round**; n-max 2 without gate
  60.39 -> 61.42. Output hashes identical in all pairs.

### 0077 at 32k: 70 varied requests, and with Q4_K experts (2026-12-22)
- No failure; end of run 11923 MiB (IQ4_XS) and 12114 MiB (Q4_K) of 12206. Q4_K + 0077 at 32k, 6 prompts: **67.21, 67.29 t/s**,
  26.1 ms per round (without 0077: 66.2-66.3, 26.45).

### Latency inside three small kernels: 0078, 0079, 0080 (2026-12-22)
- Profile of 0077 that led here, one vs two drafts, kernel ms per round, K40m / K40c: target pass 26.8 / 25.2 (2 tokens) and 32.0 / 30.9
  (3 tokens). The third token costs +0.9 / +0.9 in `hc_pre` alone, +2.4 / +2.1 in the experts, +0.8 / +0.3 in the joint attention
  projections, nothing in the AllReduce.
- Pattern in all three: far more time than their bytes need. Causes: x read again per row or token, a second phase of reads that
  starts only after the product, more blocks than fit on the card at once.
- us per launch, K40m / K40c (`bench/hcpre.cu`, `bench/router2.cu`, `bench/narrow2.cu`):

  | kernel | launches per round | 2 tokens | 3 tokens |
  |---|---|---|---|
  | 0078 hc_up + HC_PRE, x in registers | 69 | 22.5 / 22.2 -> 19.8 / 18.2 | 32.5 / 35.1 -> 22.2 / 20.3 |
  | 0079 router + top-8, x in registers, gate row in its own block, value-only top-8 rounds | 40 | 22.3 / 22.4 -> 17.8 / 17.9 | 24.4 / 24.3 -> 19.4 / 18.9 |
  | 0080 shexp down + MoE tail, tail reads issued first (K40m: 64 blocks instead of 128) | 40 | 18.1 / 12.8 -> 12.3 / 10.6 | 16.2 / 16.2 -> 13.7 / 12.2 |

- Server, off -> on:

  | patch | test | ms per round | t/s |
  |---|---|---|---|
  | 0078 | 24 prompts, Q4_K experts, n-max 1 | 26.12 -> 25.97 | 66.79 -> 67.20 |
  | 0078 | 6 prompts, n-max 1 / n-max 2 | 26.6 -> 26.4 / 34.9 -> 34.3 | 66.6 -> 66.4 / 61.3 -> 62.4 |
  | 0079 | 24 prompts, Q4_K experts, n-max 1 | 25.90 -> 25.71 | 67.38 -> 68.04 (acceptance 74.5 -> 74.9 %, part of it is luck) |
  | 0080 | 6 prompts, off/on/on/off | 26.15 -> 25.9 | 66.89, 67.02 -> **67.63, 67.67** |

- 0080 is bit-identical (all hashes equal). 0078 and 0079 add in another order, so texts change: 6 prompts moved the acceptance from
  77.4 to 75.3 %, with 24 prompts it is 74.7 vs 74.5 %. **Use `bench/head_test2.py` (24 prompts) for anything that is not
  bit-identical**, 6 prompts cannot tell 2 points of acceptance from chance.
- KLD against the exact 1-token base, 0078 + 0079: 0.0020 (`-ub 1`), 0.0027 (`-ub 2`), 0.0023 (`-ub 3`), old kernels at `-ub 2`
  0.0024, each +-0.0001-0.0002: noise. Top-1 98.7 / 98.5 / 98.7 % vs 98.9 %. PPL ratio 0.9998-1.0009 +- 0.0012.
- v3 head with 2 drafts (gate 0.9, 24 prompts) after 0079: 66.53 vs 68.04 t/s at n-max 1. Both got faster, the gap stays 2.2 %.
- Peak temperatures of the runs: K40m 62 C, K40c 76 C.

### Patch 0081: cold instruction caches (2026-12-22)
- **Finding:** a microbenchmark that repeats one kernel measures it with warm instruction caches. In the decode graph every kernel runs
  after ~10 other kernels and megabytes of weights, so its code is fetched from DRAM at each launch, ~800 launches per round and card.
  Straight-line code costs 1-12 us per launch that way. hc_down: 19.5 us warm, 27.2 in the live profile.
- `bench/cold.cuh` reproduces it: before every launch it runs 12 other kernels and reads 4 MB. **Tune kernels with `cold_time`, not
  with a loop over one kernel.** `bench/codesize.py <lib> [regex]` lists code bytes and registers per kernel.
- How it was found: an hc_down setting (6 rows per block) that was 23 -> 19.6 us in the warm benchmark made the server slower
  (67.58, 67.60 -> 67.46, 67.46 t/s; n-max 2 62.73 -> 62.52; dropped). Ruled out by test: TLB misses (weights spread over 10 GB: same time),
  x freshly written, alignment, a different compile (same machine code).
- Change: fewer unrolled rows / smaller blocks, chosen per card with the cold benchmark. us per launch, K40m / K40c:

  | kernel, 2 tokens | old | new |
  |---|---|---|
  | router + top-8 | 22.5 / 22.1 | 20.4 / 20.0 |
  | shexp GLU | 18.6 / 18.3 | 16.2 / 14.6 |
  | hc_down | 26.2 / 25.8 | 24.9 / 22.8 |
  | attention output | 35.9 / 32.5 | 31.7 / 30.7 |
  | joint attention projection (GDN layers) | 82.0 / 79.8 | 78.0 / 72.2 |
  | joint attention projection (QSA layers) | 66.5 / 62.5 | 60.8 / 57.3 |
  | experts gate/up IQ4_XS, K40m | 103 | 100 |
  | experts down q4_K / q5_K, K40c | 49.2 / 59.6 | 44.5 / 57.1 |
  | experts gate/up q4_K, K40c | 75.2 | 70.6 |

  3 tokens: shexp GLU 29.3 / 23.7 -> 17.0 / 17.2, attention output 47.4 / 46.2 -> 40.4 / 36.4.
- Server, off -> on (`KG_COLD_CFG=0` restores the old settings):

  | test | ms per round | t/s |
  |---|---|---|
  | 6 prompts, Mix-33G, n-max 1, off/on/on/off | 25.9 -> 25.0 | 67.73, 67.69 -> **70.44, 70.25** |
  | 6 prompts, Mix-33G, n-max 2 | 34.1 -> 33.1 | 62.89 -> 64.63 |
  | 24 prompts, Q4_K experts, n-max 1 | 25.55 -> 24.72 | 68.44 -> **71.03** (acceptance 74.9 -> 75.6 %, part of it is luck) |

  Some texts change by rounding; prompts with the same text gain 3.3 %.
- KLD against the exact 1-token base (Mix-33G): 0.00217 +- 0.00012 (`-ub 2`), 0.00213 +- 0.00010 (`-ub 3`), old settings 0.0024: noise.
  Top-1 98.9 / 98.7 %.
- v3 head with 2 drafts, 24 prompts: gate 0.9 68.92 t/s (29.54 ms, acceptance 71.6 %), gate 0.8 68.37, vs 71.03 at n-max 1: 3.0 % behind.
  The second draft did not get cheaper relative to the round.
- Peak temperatures: K40m 62 C, K40c 76 C.
- Next candidates: GDN (9.3 KB of code, and ~90 registers per thread, so the K40m holds 75 of its 128 blocks at once: ~56 us vs 44 on
  the K40c; `bench/cold3.cu`), the fused AllReduce + hc_post + norm (4.8 KB, most of it behind the exchange; `bench/arhc.cu` tries helper
  blocks that pull that code into L2 during the exchange, not run yet).

### Patch 0082: compact indexer cache, 40k -> 56k context (2026-12-23)
- The indexer cache kept raw key | pooled key for every cell (5.5 MiB per 1k tokens, mirrored on both cards). Now: a ring of raw keys
  (768 or more rows) + one row per pool of 4. `KG_QSA_COMPACT=0` = old layout; the new one needs `-np 1`.
- VRAM per card at 32k: 11577 -> 11423 MiB. **57344 cells: 11749 at load, 12154 of 12206 at the end of the test**: tight, 52k is the
  setting with some reserve.
- Speed at 32k, 6 prompts: 70.11 -> 70.08 t/s, same ms per round.
- 54056-token prompt at `-c 57344`: hidden word found, 386 s (140 t/s), then 58.6 t/s. Image, long text, the same image again: same answer.
- Rollbacks, edited turns, two conversations in turn (`bench/state_test.py`, 14 requests): same hashes as the old layout, no refused rollback.
- **Texts of short prompts differ, and this is not the cache:** with `KG_HC_FUSE=0` all logprobs are bit-identical to the old layout
  (6 prompts x 256 tokens, `bench/lp_test.py` + `lp_cmp.py`). With the fusion on, the old layout differs from itself without fusion by as
  much as from the new layout. Reason: `hc_up + HC_PRE` fuse only if the output does not overlap the input in the compute buffer, so
  every change of the memory layout picks other fusions, and the fused kernel adds in another order.
- Found with `bench/nodehash.py` (hash of every node output) + `bench/hashcmp.py` (aligns two runs). Outputs that a fusion does not write
  (`ffn_moe_out`, `ffn_shexp`) show up as different there and mean nothing.
- **For later: check graph or memory changes with `KG_HC_FUSE=0` on both sides.** Then "bit-identical" can be tested at all.

### Patch 0083: K/V cache in q8_0 (2026-12-23)
- `-ctk q8_0 -ctv q8_0` and the same for the draft head (`-ctkd q8_0 -ctvd q8_0`). The tile kernel dequantizes the rows itself, in the
  sparse form too. Before, a quantized K/V cache went to the vec kernel (one head per block, each head reads K/V again).
- VRAM per card at 32k: 11424 -> 11262 MiB. 5.84 instead of 11 MiB per 1k tokens.
- Speed at 32k, 6 prompts: 70.09 -> 69.25 t/s, 25.0 -> 25.4 ms per round.
- Quality, KLD (`-ub 512`, lower is better):

  | cache | vs exact 1-token logits of Mix-33G | vs BF16 model |
  |---|---|---|
  | f16 | 0.00232 | 0.01073 +- 0.00040, top-1 96.19 % |
  | K q8_0 only | 0.00507 | |
  | V q8_0 only | 0.00570 | |
  | K and V q8_0 | 0.00568 +- 0.00025 (`-ub 2`) | 0.01090 +- 0.00042, top-1 96.25 % |

  Measurable against the same model, **not measurable against the BF16 model**, which is the comparison that counts. For scale: the
  IQ4_XS experts alone cost 0.0198.
- Rollbacks and edited turns (`bench/state_test.py`) ok. The compact indexer cache stays F16.

### Patch 0084: MoE router weights only in F16 (2026-12-23)
- The F32 `ffn_gate_inp` stayed in VRAM next to the F16 copy of 0061. Now the loader converts them, there is one copy.
  `KG_ROUTER_F16_LOAD=0` = old. VRAM per card at 8k: 11123 -> 11041 MiB.
- KLD with `-ub 2` exactly the same (0.005684), prefill (`-ub 512`) 0.002279 vs 0.002322: noise.
- The architecture is not known yet when the tensors are created, so the loader picks them by name and shape (2048 x 256).

### Patch 0085: top-k above 44.8k cells in one launch (2026-12-23)
- Rows that do not fit in shared memory are read from global memory in every pass, instead of the 10-launch radix select.
  `KG_TOPK_WIDE=0` = old. 54k-token prompt: same text, decode there 57.8 -> 58.8 t/s.

### Patch 0086: sparse QSA attention in the prefill (2026-12-23)
- The prefill computed all cells of the cache for every token, although only 2051 are selected. Now the sparse kernel runs as soon as the
  cache holds 4 times the selection (8.2k cells). `KG_FA_SPARSE_PP=<n>` = that factor, 0 = old.

  | prompt | before | after |
  |---|---|---|
  | 38.5k tokens, K/V q8_0 | 245 s (156 t/s) | **183 s (208 t/s)**, factor 2: 182 s |
  | 38.5k tokens, K/V f16 | 242 s | 181 s (211 t/s) |
  | 54k tokens | 386 s (140 t/s, f16) | 262 s (206 t/s, q8_0) |
  | 98k tokens, `-c 102400` | | 491 s (200 t/s), then 54.8 t/s |

- The hidden word was found every time.

### Patch 0087: no partial results for large attention batches (2026-12-23)
- With 512 queries the output tiles alone fill many waves of blocks, but the launcher still split the cells of a tile over blocks (partial
  results in the memory pool, second pass to combine them). `KG_FA_PP_ONE=0` = old. Prefill at depth 0: pp512
  255.3 / 254.3 (old) vs 254.4 / 254.4, pp4096 254.4 / 255.3 vs 254.8 / 255.9 t/s: speed neutral, saves the partial results (4 MiB each).

### Context sizes with 0082-0087 (2026-12-23, K/V q8_0, image projector on the CPU)
| `-c` | MiB per card at load | at the end | |
|---|---|---|---|
| 49152 | 11314 | 11650 | ok |
| 57344 | 11394 | 11707 | ok |
| **90112** | **11716** | **12130** | full test ok: 86k-token prompt (427 s, 202 t/s, then 54.8 t/s), image before and after, state test, 40 varied requests |
| 102400 | 11837 | 12136 | 98k-token prompt ok, then **out of memory** in the requests after it |

### Patch 0088: QSA attention over cell lists, 88k -> 100k context (2026-12-23)
- The graph built a mask over the whole cache per token (1 MiB per 1k cells at 512 tokens), the attention turned it back into a list of the
  2051 selected cells. Now one kernel writes the list and the attention reads it, no mask. `KG_QSA_LISTS=0` = old.
- **Bit-identical** (`GGML_CUDA_DISABLE_FUSION=1` on both sides, 4 prompts of ~9k tokens, all logprobs). The first version was not: the
  tail cells come newest first, the mask gives ascending order, and the order of the list is the order of the sums.
- VRAM per card: 8.2 -> 6.4 MiB per 1k tokens of context; at 49k 11314 -> 11276 MiB.
- Speed: short prompts unchanged (69.09 vs 69.07 t/s, same texts, they use the dense path), at 38k depth 60.9 -> 62.4 t/s decode, prefill
  182 vs 185 s (other blocks order, about noise).
- **`-c 102400` passes the full test** with the image projector: 11644 MiB at load, 12057 at the end (149 left). 98k-token prompt 500 s
  (196 t/s), then 55.4 t/s, word found; image before and after; state test; 40 varied requests; 69.0 / 69.5 t/s on the 6 prompts.

### Patch 0089: GDN kernel without the unaligned path, +0.85 % (2026-12-23)
- With the prologue the kernel runs only for S_v 128, where all rows are 16-byte aligned: the launcher asserts it, the second code path is
  gone. k and the kept k as float4, q loaded inside the output loop. The gain is less code to fetch (the instruction cache is cold).
- Cold, us per launch, 0 / 1 / 2 pending tokens (`bench/cold3v.cu`): K40m 48.9 / 54.3 / 58.6 -> **46.3 / 49.8 / 51.6**, K40c 39.9 / 42.9 /
  45.2 -> **35.3 / 37.9 / 39.7**. Without the change to q: K40m the same, K40c 1 us slower. 2 or 8 columns per warp: worse on both.
- Server, 6 prompts, twice each: **68.94 / 68.98 -> 69.51 / 69.58 t/s**, 25.45 -> 25.25 ms per round, all texts the same.
- Bit-identical: all logprobs of 4 x 160 tokens after ~9k-token prompts (`KG_HC_FUSE=0`).

### Negative: another AllReduce + hc_post kernel (`bench/arhc.cu`, 2026-12-23)
- Loops instead of unrolled sums, 0 / 1 / one per token helper blocks that load the code early. The production kernel is the fastest or
  within noise everywhere: cold 17.1 / 17.9 / 19.3 us (1 / 2 / 3 tokens) on the K40m, 24.8 / 35.6 / 46.0 on the K40c; the others 0-2.5 us
  slower. Closed.

### Where the VRAM goes at 100k (2026-12-23)
- Per card, `-c 102400`, K/V q8_0, batch 512, image projector on the CPU. MiB:

| part | MiB |
|---|---|
| model | 10365 |
| K/V + indexer cache + GDN state | 531 + 65 + 35 |
| compute buffer, target | 150 |
| draft context (K/V 60, compute 128, rest overhead) | ~308 |
| scratch pools (dequantised weights in the prefill) | 64 + 32 |
| captured CUDA graphs (~120) | ~190 |

- From load to the end of the full test it grows by 350-410 MiB: pools, captured graphs and what the first run allocates.

### Prefill in batches of 1024 at 100k: `-ub 1024 --spec-draft-n-ubatch 128` (2026-12-23)
- `-ub 1024` alone needs 250-300 MiB more and fails from ~82k on. The draft context does not need a large batch: with
  `--spec-draft-n-ubatch 128` its compute buffer shrinks and `-c 102400` runs. `-ub 2048` does not load.
- 98k-token prompt **500 -> 421 s** (196 -> 233 t/s), 38k 185 -> 155 s; llama-bench pp4096 254 -> 297 t/s. Decode the same: 68.9-69.4 t/s,
  55.8 t/s at 98k depth.
- VRAM 11699 MiB at load. `bench/stress.py` twice (160 prompts of up to ~15k tokens, 16 images from 320x200 to 1920x400, 8 growing chats)
  with the 98k prompt in between: 12070 -> 12124 -> **12132 of 12206 MiB**, then no growth for the whole second half. 74 MiB left.
- `KG_ID_GEMV_MAX=1024` (expert GEMVs instead of the grouped GEMM for all batches): pp512 256 -> 207 t/s, so 256 stays.

### Patch 0090: grouped expert GEMM uses all warps for narrow tiles (2026-12-23)
- Profile of 1024-token batches at depth 2k-6k, ms per 2048 tokens: `kepler_mmid_gemm` 2004 of 4025 on the K40m, 1352 of 3042 on the K40c. The K40m
  sets the pace.
- A tile has 64 columns, 16 per warp, but an expert gets ~16 columns on average in a batch of 512. One warp did all the FMAs, and the same
  warp of every block, so probably on one of the 4 schedulers of the SM. Now the idle warps take 1/2 or 3/4 of the rows. The q4_K / q5_K
  scales no longer go through an indexed array in local memory (3-6 %).
- `bench/mmid2.cu`, ms per call, production -> new, all outputs bit-identical:

| shape, tokens | K40m | K40c |
|---|---|---|
| gate/up iq4_xs, 512 / 1024 | 8.51 -> 5.93 / 10.54 -> 8.29 | 4.91 -> 4.44 / 6.73 -> 6.29 |
| gate/up q4_K | 8.57 -> 5.44 / 10.77 -> 7.94 | 5.03 -> 4.20 / 6.91 -> 6.11 |
| down q4_K | 10.12 -> 6.09 / 12.39 -> 8.80 | 5.40 -> 4.33 / 7.33 -> 6.33 |
| down q5_K | 10.26 -> 6.24 / 12.47 -> 8.91 | 5.54 -> 4.38 / 7.45 -> 6.37 |

- Tried on top, no gain: 8-byte shared memory banks (0 %), 4 x 8 or 2 x 8 tiles per thread (-3..+1 %, `mmid_w8.cuh`), steps of 16 k with 8 KB per
  block for 4 instead of 3 blocks per SM on the K40m (+1-4 % there at 1024, -1..-6 % on the K40c, `mmid_k16.cuh`).
- End to end: `-ub 512` pp512 **255.8 -> 276.0**, pp4096 254.4 -> 277.7 t/s; `-ub 1024` pp4096 296.6 -> 303.6; server, 38k prompt 155 -> 148 s.
  Less than the kernel gain suggests; the profile at depth follows.
- Same texts and logprobs (4 x 160 tokens after ~9k-token prompts, 38k prompt).

### VRAM test of both cards (`bench/vramtest.cu`, 2026-12-23)
- 12032 MiB per card, 72 patterns (constant, alternating, pseudo random), 3 reads each: **0 wrong reads on both**. No Xid in the kernel log.
- The K40m has 2 pages retired for double-bit errors in its InfoROM, date unknown; with ECC off no new errors are counted. Repeat the test
  (4 minutes, server stopped) if texts ever look wrong.

### Prefill profile at depth 41k-45k, batches of 1024 (2026-12-23, `bench/ab105.sh`)

| ms per 1024 tokens | K40m | K40c |
|---|---|---|
| grouped expert GEMM | 805 | 611 |
| sparse attention, `flash_attn_tile<256,256,1,8>` | 536 | 350 |
| lightning indexer | 187 | 103 |
| GDN kernels | 175 | 148 |
| hc_post | 122 | 121 |
| top-k rows | 60 | 44 |
| q8r dequant for the dense GEMMs | 50 | 50 |
| shared-expert tail | 36 | 31 |
| all kernels kprof3 sees | 2127 | 1605 |

- Wall time is ~3.7 s per 1024 tokens. kprof3 does not see the cuBLAS SGEMMs of the dense weights; they should be most of the rest
  (inferred, not measured), the AllReduce was 0.5-0.8 s of it before 0091.
- llama-bench with kprof, before 0091: pp40960 271 t/s, pp45056 270.5 t/s over the whole prompt, against 302 for pp4096 without kprof.

### Patch 0091: AllReduce copy path sends and receives at the same time (2026-12-23)
- Batches go through host memory. A card first sent its half and then received the other one. Both cards have a separate copy engine per
  direction, so the receive now runs on its own stream; the add waits for the own last send chunk. `KG_AR_DUPLEX=0` = old.
- `bench/pcie2.cu`: K40m 12.3 GB/s one way, 9.7 each way when both run; K40c (Gen2 x4) 1.68 out, 1.56 in, 1.43 each way. An 8 MB AllReduce:
  10.47 -> **6.17 ms**. The K40c slot sets the pace: a wider slot would help prefill only.
- `-ub 512` pp4096 271.5 -> 280; `-ub 1024` **302 -> 317 t/s (+5 %)**; server, 38k prompt 148 -> 144 s (265 t/s). Decode unchanged (69.1 t/s, it
  uses the small-tensor path). Texts and logprobs identical.

### Neutral: PLE rows gathered by the server instead of a CPU graph split (2026-12-23, PLAN 14)
- Idea from chonk.cpp. `bench/fake-plehost.diff`: the input's `set_input()` reads and dequantises the rows, the graph gets a plain F32 input.
- The table on disk is not the limit either (`bench/plepp.py`, one prompt twice, 13.6k and 15.8k tokens):

| t/s | new text | same text again |
|---|---|---|
| CPU split (as before) | 269.0 / 271.6 | 273.2 / 272.8 |
| host gather | 268.1 / 271.1 | 272.8 / 272.4 |

- Decode 69.5 in both, same texts. So the CPU split costs nothing measurable and pinned host memory cannot gain more than the ~1 % of disk
  reads. Reverted, item closed. ~1 CPU core is busy during prefill in all four cases, so that is not the gather.

### Other projects checked: chonk.cpp, ds4-recipe (2026-12-23, read only)
- **chonk.cpp** (MIT, large MoE on one 24 GB RTX card): PLE host gather tested above. Expert streaming, tensor-core and AVX-512 kernels do not
  apply (all experts are in VRAM). DFlash-2 drafts: 1295 of 3000 drafts accepted at 4 per round there = ~2.7 tokens per round; with ~45 ms for a
  5-token pass here ~58 t/s against 69 (calculated, not measured), stays closed.
- **ds4-recipe** (notes on DeepSeek V4.1 Flash on Strix Halo): two heads per K/V load gave a tie in production there; skipping fully masked tiles
  only helps short or ragged rows, and since 0088 we read cell lists without masked rows. Their confidence / cost scheduler for the draft
  length: every refinement on top of it topped out near +2 %, so our calibrator item is low priority. Persistent K/V files are the useful idea.

### Saving a long chat to disk and loading it after a server restart (`bench/slottest.py`, `ab109.sh`, 2026-12-23)
- llama-server can do it already: `--slot-save-path <dir>`, then `POST /slots/0?action=save` or `restore` with `{"filename": "x.bin"}`. The file has the
  target state, the context checkpoints and the draft state. Production flags at 100k, image projector loaded:

| chat | file | save | restore | next turn | without the file |
|---|---|---|---|---|---|
| 12331 tokens | 430 MiB | 0.4 s | not run | | 46 s prompt |
| 98331 tokens | 1477 MiB | 1.7 s | **4.0 s** | 6.7 s in total, 251 new tokens | ~7 minutes |

- After the restart the second turn gave the same 128-token text as before it, and an edited second turn was served from a checkpoint (15 new tokens).
  The logprobs of the two runs are not bit-identical; how far apart they are was not measured.
- Not automatic: something has to call save before a stop and restore after a start. The files hold the chat text in the clear.

### 0091 in production: service check (`bench/ab98.sh`, 2026-12-23)
- Binaries 0001-0091 (AVX build), `-c 102400 -ub 1024 --spec-draft-n-ubatch 128`, K/V q8_0, image projector loaded: images 14.2 / 70.3 / 4.5 s, 98k prompt
  **390 s (251 t/s)**, was 500 s with 0088 and `-ub 512`, then 56.1 t/s at that depth, secret word found, 40 mixed requests ok, 69.58 t/s on the 6 prompts.
- 12064 of 12206 MiB per card at most, 62 / 72 C, no restarts.

### Prefill: how much a smaller AllReduce wire can give (`bench/ab111.sh`, 2026-12-23)
- Upper bound for a half-size format: all large reductions sent as BF16 (`GGML_CUDA_AR_BF16_THRESHOLD=1000000`, loses precision, measurement only):
  pp4096 at `-ub 1024` 317.3 / 317.9 -> 338.3 / 336.2 t/s, **+6.3 %** = ~190 ms per 1024 tokens.

### 0092: AllReduce of prompt batches in block-scaled int16 (`bench/ab112.sh`, `ab113.sh`, 2026-12-23)
- Large reductions send int16 values with one F32 scale per 32 of them instead of F32, about half the bytes. Both cards add the same two decoded
  values without fma, so they still hold bit-identical results. Decode keeps F32. `KG_AR_BFP=0` is the old wire, `2` int8.

| wire | pp4096, `-ub 1024`, 3 runs | KLD to the exact logits of our model | same top 1 | KLD to BF16 weights | same top 1 |
|---|---|---|---|---|---|
| F32 | 317.4 / 317.3 / 317.1 | 0.0023 | 98.7 % | 0.0109 | 96.2 % |
| **int16** | **335.4 / 333.3 / 334.9 (+5.4 %)** | 0.0031 | 98.6 % | 0.0107 | 96.4 % |
| int8 | 347.8 / 348.8 / 349.2 (+9.9 %) | 0.0089 | 96.8 % | 0.0114 | 96.6 % |
| BF16 | (338.3 / 336.2 on another build) | 0.0069 | 97.1 % | 0.0112 | 96.4 % |

- int16 is within the noise against BF16 weights and close to it (0.0023-0.0028) against our own exact logits. int8 is not: rejected, although its
  distance to the BF16 weights hides under the quantisation error of the model.
- The report of 2026-12-23 expected int8 with a scale per 32 values to be more accurate than a 16-bit float wire. Measured the other way round.
- KLD runs need `-b 512 -ub 512`: with 1024 the perplexity tool runs out of memory in every variant.

### 0093: sparse prefill attention with K, V and Q in registers (`bench/qsapp.cu`, `ab115.sh`, 2026-12-23)
- Why the tile kernel was slow: every head reads K, V and Q from shared memory again, ~5 bytes per FMA (counted from the code). The new kernel keeps
  4 heads x 8 dims per lane in registers; a cell is loaded and decoded once per warp from the read-only cache. Scores: reduce-scatter over the lanes.

| ms, 1024 queries x 2051 cells, 8 heads | K40m | K40c | registers |
|---|---|---|---|
| tile kernel in the model (profile at 41k) | 49-53 | 32-35 | |
| first version (a loop kept its array on the stack) | 46.0 | 27.6 | 128 |
| no stack, 8 cells at once | 35.4 | 19.1 | 128 |
| **4 cells at once, `__launch_bounds__(64, 8)`** | **31.2** | **17.2** | 125 |
| 8 heads per warp | 40.7 | 19.4 | 195 |
| 2 / 4 warps share the cells of a head | 40.3 / 45.9 | 17.6 / 18.4 | 121-128 |
| fewer registers (96 / 80 / 64), more blocks | 36.4 / 41.1 / 81.6 | 20.4 / 25.5 / 57.9 | spills |
| half the dims per warp, 4 warps per block (`qsapp2.cu`) | 37.2 | 21.7 | 95 |

- Model, pp4096 at depth 16384, `-ub 1024`: 299.1 / 299.5 -> **314.1 / 312.5 t/s (+4.7 %)**.
- KLD over 8192 positions of a 16k context against the tile kernel: 0.0010, same top 1 99.6 %. Yardstick: 0.0020 / 99.5 % for 0092 on / off.
- `KG_QSA_PP=N`: used from N blocks (tokens x K/V heads) on, default 256, 0 = off. Not tried yet: 128 (the draft head's prompt batches).

### Draft head with only the end of a long prompt: worse drafts (`bench/wintest.py`, `ab114.sh`, 2026-12-23)
- 3 documents of 24k tokens, 3 questions each, 320 tokens per answer, no suffix drafts. All texts identical, only the drafts change:

| prompt tokens the head sees | prompt t/s | accepted: code / en / ru | generation t/s |
|---|---|---|---|
| all | 275 | 82.1 / 85.4 / 85.8 % | 64.72 |
| last 8192 | 291 (+5.9 %) | 72.9 / 80.5 / 80.2 % | 63.16 |
| last 4096 | 295 | 72.1 / 79.5 / 80.2 % | 62.76 |
| last 2048 | 297 | 70.4 / 77.2 / 79.2 % | 62.32 |

- The loss hardly depends on the window, so the length is not the main cause. Guess, not tested yet: the start of the sequence is missing.
  Next: first N + last W tokens (`ab116.sh`).

### Draft head: the start and the end of a long prompt are enough (`bench/wintest.py`, `ab118.sh`, 2026-12-23)
- The guess from `ab114` holds: with the first tokens kept, most of the acceptance comes back. Same test (3 x 24k tokens, 9 answers, texts identical in
  every run), all on 0093:

| the head sees | prompts, s | accepted: code / en / ru | generation t/s |
|---|---|---|---|
| all | 253.0 | 80.5 / 87.1 / 85.3 % | 64.56 |
| first 64 + last 4096 | 235.5 | 77.4 / 83.1 / 84.2 % | 64.10 |
| **first 1024 + last 4096** | **236.3 (-6.6 %)** | 79.4 / 85.6 / 85.3 % | **64.74** |
| first 1024 + last 8192 | 240.2 | 78.7 / 85.8 / 84.9 % | 64.70 |

- The lost point of acceptance is within the noise of ~520 rounds per group and does not show in t/s. Default from the next patch on.
- "All" is the run with `KG_QSA_PP=128` (sparse kernel also for the head's prompt batches).

### Tuned head v3 per kind of text: two drafts pay for code only (`bench/grouptest.py`, `ab117.sh`, `ab118.sh`, 2026-12-23)
- Q4_K-expert model, temperature 0, 6 code / 3 English / 3 Russian prompts, t/s:

| head, drafts | code | en | ru |
|---|---|---|---|
| stock, 1 (two runs) | 80.3 / 80.2 | 73.2 / 73.1 | 72.7 / 72.7 |
| v3, 1 | 79.9 | 73.2 | 73.0 |
| v3, 2 | **83.9** | 68.9 | 67.6 |
| v3, 2, `KG_MTP_P_NEXT=0.6` | 83.3 | 69.2 | 68.0 |
| v3, 2, `KG_MTP_P_NEXT=0.9` | 83.3 | 71.6 | 70.5 |
| thinking on: stock, 1 | 76.6 | 71.3 | 71.9 |
| thinking on: v3, 2 | 76.5 | 65.7 | 66.6 |

- A round costs 24.4 ms with 1 draft and 32.6 ms with 2, so the second pays when both get accepted in more than ~60 % of the rounds.
- `bench/mtpsim.py` replays the logged rounds (4570 without, 5379 with thinking) under other rules. A fixed limit on p(first) gets close (> 0.98: code 82.9,
  text 73.2); p(first) x recent acceptance of the first token (mean over ~16 rounds) > 0.75 does best: code 83.3 (always two: 80.9), text 73.8 (always one: 71.8). Limit chosen on the same prompts.

### 0094: indexer scores of prompt batches with tokens and heads in registers (`bench/idxpp.cu`, `ab118.sh`, `ab119.sh`, 2026-12-23)
- The tile kernel needs 33 KB of shared memory per block, so one block fills an SMX on the K40m. The new kernel uses none: 2 tokens x 4 heads per warp,
  4 dims per lane, 4 keys at once from the read-only cache, 4 warps of a block on the same keys.

| ms per op, 1024 tokens | K40m | K40c |
|---|---|---|
| tile kernel | 20.65 | 10.15 |
| **2 tokens, 4 keys, 4 warps, 512 keys per block, `__launch_bounds__(128, 6)`** | **8.92** | **8.05** |

- Model, pp4096 at depth 32768, `-ub 1024`: 304.4 / 304.1 -> **309.8 / 310.2 t/s (+1.9 %)**. No new kernel with stack.
- KLD over 8192 positions of a 16k context: 0.0012, same top 1 99.6 %. Yardstick (0092 on / off): 0.0020 / 99.4 %.
- `KG_QSA_INDEX=0` restores the tile kernel. Decode is not touched (needs 64 tokens or more).

### Swap the draft head without a second 33 GB file (`bench/mtp-tail.py`, 2026-12-23)
- `blk.40.*` are the last 30 tensors of our files. The tool saves them (0.6 GB), writes the donor's block there and patches type and offset in the
  header. Checked on `Mix-q4k-mtp-v3.gguf`: with the stock block in it header and tail equal `Mix-q4k.gguf`, after `restore` they equal the
  original (sha256). A few seconds.

### 0096: requests with tools keep the fast candidate selection, +7.6 % (`bench/grouptest.py`, `tooltest.py`, `ab121.sh`, `ab124.sh`, 2026-12-23)
- Found by a code review of another session: a tool in the request means a lazy grammar, and any grammar or reasoning budget switched off the prefilter
  (0036) and the top-M on the cards (0054). Now the full 250k logits are used only when the grammar runs before the chain or the budget forces its end.

| t/s, a tool offered in each request | code | en | ru | ms/round |
|---|---|---|---|---|
| before, T = 0 | 74.1 | 68.6 | 65.9 | 25.8-26.4 |
| **after, T = 0** | **79.9** | **73.8** | **70.8** | 24.0-24.5 |
| before, T = 0.7 | 71.8 | 66.4 | 65.2 | 26.5-27.1 |
| **after, T = 0.7** | **77.4** | **71.6** | **70.1** | 24.5-25.1 |

- All 36 texts are identical (fixed seeds). `tooltest.py`: real calls, a forced call, a JSON schema, a thinking budget that runs out, thinking + tools,
  each at T = 0 and 0.7: all 12 answers identical, 3-8 % faster.

### 0097: suffix drafts from the start of a long prompt (`bench/copytest.py`, `ab124.sh`, 2026-12-23)
- The window was still 32768 tokens. 45k-token prompt, "repeat the first 60 lines": 67.5 (0091) -> **78.3 t/s (+16 %)**, same text, 177 -> 249 drafted
  tokens, all but one accepted. No effect on shorter prompts.

### 0098: draft length by expected acceptance; the v3 head stays out of production (`ab120.sh`, `ab121.sh`, `ab122.sh`, 2026-12-23)
- Rule from `mtpsim.py` in the server, v3 head, `--spec-draft-n-max 2`, Q4_K-expert model, T = 0:

| t/s | code | en | ru | thinking on: code / en / ru |
|---|---|---|---|---|
| **stock, 1 draft** | 80.3 | 73.1 | 72.8 | 76.7 / 71.4 / 71.9 |
| v3, always 2 | 83.8 | 68.8 | 67.5 | 76.5 / 65.7 / 66.6 |
| v3, limit 0.65 | 82.7 | 71.3 | 70.5 | |
| v3, limit 0.75 | 83.1 | 72.1 | 71.9 | 76.3 / 69.7 / 70.2 |
| **v3, limit 0.85** (default) | 82.6 | 73.0 | 72.3 | |
| v3, 0.80 up / 0.65 down | 82.5 | 72.1 | 72.3 | 76.1 / 69.8 / 70.5 |

- +3 % on code without thinking, a loss or nothing everywhere else: not worth a new head in the production model. The rule has no effect at n-max 1 and is
  there for a head tuned on our own target.
- Time per round (`bench/mtp-roundlog.diff`, `roundq.py`), ms draft / verify, means: one draft after one 1.96 / 21.8, two after two 4.07 / 27.5. **A
  change of the length costs extra:** one after two 2.47 / 23.3, two after one 3.89 / 27.9. Cause unknown; every width has its own cached graph.
- After a round of suffix drafts the head needs 11.5 instead of 4 ms: more than 4 tokens to catch up on, so no cached graph and the cache is reset.
  About 1 % of the rounds in this test, more in copy-heavy answers. Open.

### Temperature 0.7: speed of drafting, greedy against probabilistic (`ab121.sh`, 2026-12-23)
- 24 answers x 512 tokens, top-p 0.95, fixed seeds. All earlier numbers were at T = 0.

| t/s (acceptance) | code | en | ru |
|---|---|---|---|
| stock, 1, greedy draft | 77.7 (93.0 %) | 70.4 (73.2 %) | 69.3 (70.9 %) |
| stock, 1, `--spec-draft-sampling probabilistic` | 79.1 (94.4 %) | 71.2 (74.2 %) | 69.5 (71.2 %) |
| v3, limit 0.80 / 0.65, greedy | 79.9 | 69.6 | 68.7 |
| v3, limit 0.80 / 0.65, probabilistic | 81.8 | 68.6 | 67.8 |

- 2-4 % slower than at T = 0. Part of that is not sampling: here every text is new, at T = 0 the second round repeats the first and its n-gram rows are in RAM.
- Probabilistic is ahead by 0.3-1.9 %, the texts differ, so ~1 point of acceptance is noise. It also switches the suffix drafts off. Stays greedy.

### KLD of the whole prefill configuration (`ab121.sh`, 2026-12-23)
- 8192 positions of a 16k context, reference = F16 K/V, F32 AllReduce, no 0093 / 0094 kernels: q8_0 K/V alone 0.0021 (same top 1 99.4 %), **production
  (q8_0 K/V + int16 wire + 0093 + 0094) 0.0020 (99.4 %)**, perplexity +0.24 +- 0.12 %. The new parts add nothing measurable to the K/V format.
- Batches of 512, so the decode kernels and the lm_head sketch are not covered.

### Share of the cuBLAS SGEMMs in a prompt: a third (`bench/gemmprof.cpp`, `ab123.sh`, 2026-12-23)
- Difference of a 20480- and a 16384-token prompt (`-ub 1024`), ms per 1024 tokens: **1057 (K40m) / 1066 (K40c)** of ~3.2 s. 5 of 11 shapes make 88 % of it:

| weight rows x K | SGEMMs per 1024 tokens | ms K40m / K40c | GFLOPS K40m / K40c |
|---|---|---|---|
| 6144 x 2048 | 30 | 290 / 279 | 2810 / 2930 |
| 260 x 8192 | 79 | 227 / 225 | 1600 / 1600 |
| 8192 x 256 | 79 | 163 / 148 | 2190 / 2420 |
| 2048 x 2048 | 41 | 151 / 191 | 2450 / 1880 |
| 256 x 2048 | 137 | 102 / 101 | 1520 / 1530 |

### Neutral: catch-up of the draft head in fours after suffix drafts (`bench/edittest.py`, `ab126.sh`, `patches/wip-catchup-split.diff`, 2026-12-23)
- 5 or more tokens decode without a cached graph. Split into fours: 92.1 / 89.6 / 93.1 -> 91.7 / 89.6 / 92.6 t/s (rename / add comments / copy, mean of two
  runs), same texts. Two short decodes cost what the one wide decode did. Dropped.

### 0099: SGEMMs with the weight transposed, prefill +6 % (`bench/gemmshape.cpp`, `ab127.sh`, 2026-12-23)
- cuBLAS on Kepler multiplies faster with the weight stored transposed (op N) than as ggml has it (op T). ms at 1024 tokens, K40m / K40c:

| weight rows x K | op T | op N |
|---|---|---|
| 6144 x 2048 | 9.08 / 8.75 | 7.58 / 6.88 |
| 260 x 8192 | 2.75 / 2.73 | 2.43 / 2.38 |
| 8192 x 256 | 1.96 / 1.77 | 1.64 / 1.39 |
| 2048 x 2048 | 3.48 / 3.69 | 2.57 / 3.06 |
| 256 x 2048 | 0.71 / 0.70 | 0.65 / 0.62 |

- The q8_0 weights are unpacked to F32 for every batch anyway, so they are now unpacked transposed. No extra copy, no extra memory.
- pp4096 at `-ub 1024`: 332.2 / 332.9 -> **352.9 / 352.2 t/s (+6.0 %)**; at depth 32768 310.2 -> **325.7 (+5.0 %)**.
- KLD 0.000000, same top 1 100 % over 8192 positions: as far as this test sees, the same numbers. `KG_GEMM_T=0` = before.
- Computing C' = B' x A instead is not faster. F32 weights (router, `m 256 k 2048`) still go the old way.

### 0100: narrow SGEMMs split along K, prefill +1.6 % (`bench/gemmsplit.cpp`, `gemmrest.cu`, `ab128.sh`-`ab130.sh`, 2026-12-23)
- A 260 x 8192 weight times 1024 tokens runs at 1.8 of ~3.3 TFLOPS. The step-like times over the row count (`gemmshape.cpp`) fit a small number of
  blocks for 15 SMX. Split along K into 8 parts in one `cublasSgemmStridedBatched`, all SMX get work; a small kernel adds the parts up.
- cuBLAS works in 128 rows: 260 rows cost as much as 384. So the SGEMM takes 256 rows and an own kernel the 4 left over.

| ms, 1024 tokens | K40m | K40c |
|---|---|---|
| 256-260 x 8192: one SGEMM | 2.45 | 2.44 |
| split in 8, in the model | 1.59 | 1.46 |
| + sum of the parts | 0.04 | 0.04 |
| + 4 rows: 8 tokens per warp, 4 of the K per lane (one of the K: 0.28) | 0.17 | 0.18 |
| 256 x 2048: one SGEMM / split in 8 | 0.65 / 0.47 | 0.66 / 0.44 |

- pp4096 at `-ub 1024`: 351.5 / 351.4 -> **357.7 / 356.6 t/s (+1.6 %)**; at depth 32768 326.90 -> **331.74**. The first version of the 4-row kernel spilled
  registers: +0.8 %.
- KLD over 8192 positions of a 16k context 0.001565, same top 1 99.524 % (yardstick 0.0020 / 99.4 %).
- Splitting the tokens instead of K is slower. Wider weights (2048 rows and more) lose with the split. `KG_GEMM_SPLIT=0` = before.

### Full 100k check of 0100 with the production settings (`bench/ab131.sh`, 2026-12-23)
- Same settings and test as for 0001-0091 above. **98k-token prompt 390 -> 305 s (251 -> 322 t/s)**, then 57.4 t/s at that depth (56.1),
  secret word found. 6 prompts 69.61 and, after everything else, 70.01 t/s. Both images described correctly, 40 of 40 varied requests ok.
- Memory: 11700 MiB at load, 12067 of 12206 at the end, no growth in the last part. No CUDA error. At most 67 / 76 C.
- Production still runs the 0091 binaries.

### Closed: hot experts of a prompt batch through cuBLAS (`bench/gemmbatch.cpp`, `extile.py`, `ab132.sh`, 2026-12-23)
- Idea (v6 report, Q4-A): decode an expert with many tokens once to F32 and use SGEMM for them.
- The skew is there. 1024 tokens, mean over 40 layers and 16 batches, code / Russian: 200 / 161 experts in use; 59 / 67 % of the token-expert pairs
  sit in full tiles of 64 tokens, from 30 / 26 experts.
- But `cublasSgemmBatched` on such tiles (256 x 2048 and 2048 x 256, 32 to 256 tokens wide) does 1.35 TFLOPS on the K40m and 1.5 on the K40c. For the 80
  full tiles that is 4.0 ms per call plus the decode; the grouped kernel needs about 3.9 ms for them (its fit: 3.6 ms fixed + 1.8 TFLOPS). No gain.
- The strided split of 0100 reaches 2.4 TFLOPS only with 1024 tokens per matrix; experts do not have that many.
- The 50 most used experts per layer, chosen on the first half of a text, take 76 / 82 % of the pairs of the second half (top 10: 39 / 49 %).

### 0101: hc_post of prompt batches without 64-bit divisions, prefill +4.0 % (`bench/hcpost.cu`, `ab135.sh`, 2026-12-23)
- Found by the reviewing session, by reading: above 4 tokens the generic `dsv4_hc_post` ran, which gets element, stream and token from a flat 64-bit
  index. The SASS has 3 calls per element for it. 78 calls, ~122 ms per 1024 tokens on both cards.
- Indices from block and thread numbers, 4 floats at once, x read once for the 4 streams. 1024 tokens: K40m 1.636 -> **0.306 ms**, K40c 1.644 -> **0.312**;
  16 tokens 0.032 -> 0.011. Outputs bit-identical; block sizes 64 to 512 are equal.
- pp4096 at `-ub 1024`, off / on / on / off: 355.6 / **370.1 / 370.1** / 355.9 t/s. KLD on vs off exactly 0, same top 1 100 %.
- Integer divisions elsewhere (`tools`: cuobjdump, `sassloop.py`): in our own GEMV kernels two 32-bit ones per thread before the loop, none inside. Not worth a change.
  Generic `dsv4_hc_pre` has the same divisions but moves 72 MB in 0.32 ms, close to the memory limit already.

### Q4_K gate/up experts with the importance matrix (`ab133.sh`, 2026-12-23)
- The production experts were made with unsloth's importance matrix: repeated from BF16 with it, 99.8 % of the IQ4_XS blocks of the first layers are identical.
- KLD against Q8_0 experts in layers 0-23 (same 6 x 2048 tokens): IQ4_XS as shipped 0.0201 +- 0.0007, plain Q4_K 0.0196 +- 0.0009,
  **Q4_K with the matrix 0.0185 +- 0.0007** (top 1 95.6 / 95.1 / 95.4 %). The file was deleted on 2026-12-29 to free disk space.
- Q4_K costs 237 MiB per card. Next: the down experts of layers 24-39 from Q5_K to Q4_K with the matrix (-256 MiB per card), KLD and speed.

### Case rebuilt: both cards on PCIe Gen3 x8 (`ab136.sh`, `ab137.sh`, 2026-12-23)
- K40m 00:01.0 (was Gen3 x16), K40c 00:01.1 (was 00:06.0, Gen2 x4), both links Gen3 x8 under load. `bench/pcie2.cu`, GB/s one way / each way
  when both run: K40m 12.3 / 9.7 -> 6.5 / 5.6, K40c 1.6 / 1.43 -> **6.3 / 5.6**. AllReduce of 8 MB: 10.47 -> 2.71 ms with
  one stream, 6.17 -> **2.02 ms** with two (the default since 0091).
- P2P stays closed: `nvidia-smi topo -p2p r` and `w` say CNS (chipset not supported), also with both cards on the CPU root ports.
- 0101 before / after: pp4096 370.1 -> **393.8 t/s**, tg128 55.29, 6 prompts 70.0 -> 70.1 t/s, 98k prompt 305 -> **281 s** (349 t/s), then 58.2 t/s,
  same text (md5 `fce3d510`). `vramtest` of the K40m: 0 wrong reads. No errors in the log.
- Fans: board header FAN4 = K40m blower, tach is sensor `fan5`; header FAN5 = hub with 3 intake fans. pwm1 drives both together.
- `gpu-fan.sh`: 100 % now at 80 C instead of 65 C (too loud). 98k prompt + 10 min of load, K40m / K40c: 63 / 72-74 C -> **69 / 71-74 C**, at most
  73 / 76 C during the long prompt; blower ~4500 -> ~3870 rpm, intake ~1760 -> ~1650. Clocks 875 MHz throughout, same speed.

### Profile of a draft round at 95k context (`ab134.sh`, 2026-12-23)
- Target model, ms per round at 1k -> 95k, K40m / K40c: 24.91 -> 29.44 / 23.57 -> 28.09. What grows:

| kernel | K40m | K40c |
|---|---|---|
| indexer scores (10 calls) | 0.19 -> 2.40 | 0.19 -> 1.61 |
| top-k, one block per row (10 calls) | 0 -> 2.03 | 0 -> 1.99 |
| QSA attention | 0.60 -> 1.33 | 0.41 -> 1.01 |

### 0102: indexer and top-k of a draft round at long context, +10.6 % at 98k (`bench/idxdec.cu`, `bench/topkdec.cu`, `ab138.sh` - `ab140.sh`, 2026-12-23)
- Scores: `lightning_indexer_kernel_vec` takes one token per block, so both tokens of a round read all keys. New kernel (1 to 4 tokens): every warp has its
  own keys, all tokens x 4 heads in registers, reduce-scatter over the lanes. 24640 keys, K40m / K40c: 1 token 0.115 / 0.110 -> 0.035 / 0.036 ms,
  **2 tokens 0.218 / 0.206 -> 0.058 / 0.052**, 3 tokens 0.320 / 0.306 -> 0.127 / 0.095. At 2112 keys (8k context) 0.030 -> 0.014 with 16 instead of 32 keys per warp.
- Top-k of rows that do not fit in shared memory: a sample of at most 2048 columns gives a bound a little below the k-th value (rank k/step plus 4 standard
  deviations), one pass keeps the ~900 columns above it, exact selection among them. Fewer than k or more than 2048 (ties): the old 8 passes. Always exact,
  same order. 2 rows of 24640, k 512: 0.211 -> **0.080 ms**; 1024 rows (prompt): 9.5 / 9.1 -> 3.7 / 3.0 ms. Checked on smooth, tied, -inf, constant and rising rows.
  A warm start from the previous round (arXiv 2604.22312) is not needed any more: the sample costs little and has no state.
- Server, 98k prompt: generation 58.7 -> **64.9 t/s**, same text (md5 `fce3d510`); 6 prompts 70.30 -> 70.19 (noise). pp4096 at depth 64k 350.3 / 351.2 -> 357.5 / 355.8
  t/s (+1.7 %). TOP_K 534/534, LIGHTNING_INDEXER 292/292 on both cards. No spills. `KG_QSA_INDEX_DEC=0`, `KG_TOPK_SAMPLE=0` = old.
- Profile at 95k: target model 29.44 / 28.09 -> 25.4 / 24.9 ms per round (24.9 / 23.6 at 1k). What is left of the growth is the QSA attention itself (1.3 / 1.0 ms).

### Down experts of layers 24-39 in Q4_K: twice the error of Q5_K (`ab141.sh`, 2026-12-23)
- Reference = our model with Q8_0 down experts there (from BF16), 6 x 2048 tokens, decode path. Q5_K as shipped **0.0027 +- 0.0002**, same top 1 98.6 %;
  Q4_K with the importance matrix **0.0062 +- 0.0003**, 97.5 %. (Q5_K repeated from BF16: 98.1 % identical blocks.)
- With Q4_K gate/up in layers 0-23 (0.0201 -> 0.0185) the sum is 0.0228 -> 0.0247 (added up, not measured together), about the same VRAM, and an estimated
  -2.7 % ms per round. Not done: costs quality. Owner's choice. Rebuild with `exps-graft` from `bf16/down-24-39.bin`.

### Prefill after the move to x8: wire formats and profile (`ab142.sh`, 2026-12-23)
- pp4096 at `-ub 1024`, two runs: int16 wire **392.4 / 392.3**, F32 388.6 / 387.8, int8 395.7 / 396.5, int16 without duplex 388.6 / 387.2 t/s. The wire is no longer
  a lever: int16 is worth 1.1 % (was 5.4 %), int8 another 1 %. Defaults stay.
- pp at depth 41k-45k 357 t/s = 2.87 s per 1024 tokens. Own kernels K40m / K40c 1805 / 1398 ms, plus ~1060 ms of cuBLAS on each (measured earlier): the K40m is
  busy all the time, the K40c waits ~400 ms for it. ms per 1024 tokens:

| kernel | K40m | K40c |
|---|---|---|
| grouped expert GEMM | 810 | 624 |
| sparse attention | 372 | 197 |
| GDN | 176 | 177 |
| indexer scores | 105 | 92 |
| top-k | 54 | 38 |
| ssm_conv + concat | 43 | 28 |
| shared-expert tail | 37 | 31 |

### Negative: sharing the cells of neighbouring queries (`rowdump.py`, `rowunion.cpp`, `ab143.sh`, 2026-12-23)
- 49k tokens of code / Russian, batches of 1024, 2050 cells per query. Union of the lists of 2 / 4 / 8 / 32 neighbouring tokens divided by one list:
  1.25-1.39 / 1.6-1.95 / 2.1-2.8 / 3.6-5.5, growing with depth; worst layer at 41k 1.5 / 2.2 / 3.4 / 7.1. The whole batch reads 7-17 lists' worth.
- A GEMM over the union would have to run at 3-5x the ~0.28 TFMA/s of the sparse kernel only to break even. Closed.

### Negative, final: uneven split between the cards (`ab144.sh`, 2026-12-23)
- Tried again because the K40c lost its slow link. `-ts 49/51` already asks for 15.1 GB on the K40c: heads and expert groups round to large steps. Out of memory at any
  context. Together with the GDN-only split of 2026-12-18 (-2 to -4 %): **do not try again**, whatever the profile says about waiting.

### 0103: conv window read in place for prompt batches, prefill +1.5 % (`ab146.sh`, 2026-12-23)
- The fusion of concat + state store + ssm_conv + silu stopped at 32 tokens. Above that x was transposed into a concat (18 ms per 1024 tokens) and back through
  shared memory in `ssm_conv_long_token_f32` (25 / 10 ms). New kernel over chunks of 32 tokens, one thread per channel, rows of x read as they are; the state is
  written by a second launch, because the first chunk still reads the old one.
- ms per 1024 tokens, K40m / K40c: 43 / 28 -> **5.4 / 5.5**. pp4096 off / on / on / off: 393.3 / **396.3 / 399.2** / 390.7 t/s. KLD on vs off exactly 0.
  `KG_CONV_LONG=0` = old.

### Joint KLD of the production configuration, and its noise floor (`ab145.sh`, `ab147.sh`, 2026-12-23)
- Reference: same weights, F16 K/V, F32 wire, generic kernels, no sketch. Against it the full production set (q8_0 K/V, int16 wire, 0083-0102 on):

| text, path | KLD | same top 1 | TV after top-k 40 | perplexity |
|---|---|---|---|---|
| mixed, 6 x 2048, decode path | 0.0056 +- 0.0002 | 97.7 % | 0.0220 | +0.02 +- 0.16 % |
| same, with the lm_head sketch | 0.0468 +- 0.0016 | 97.6 % | 0.0241 | +5.5 +- 0.7 % |
| code, 16k prompt | 0.0020 +- 0.0002 | 99.4 % | 0.0060 | +0.19 +- 0.13 % |
| English prose, 16k prompt | 0.0099 +- 0.0004 | 96.4 % | 0.0295 | +0.09 +- 0.19 % |
| Russian prose, 16k prompt | 0.0080 +- 0.0003 | 96.8 % | 0.0275 | -0.13 +- 0.18 % |

- The sketch only changes the tail behind the likely tokens, as known (0062): with top-k it costs 0.002 of TV. `KG_TARGET_SKETCH=0` for sampling from the full vocabulary.
- English prose taken apart, against the same reference: other rounding order (0099 + 0100) 0.0049, `-ub 256` instead of 512 0.0063 = **the noise floor**; all own kernels
  with F16 K/V **0.0068**; q8_0 K/V alone **0.0100**. So the kernels are at the floor and the K/V format is the only measurable part, the price of 100k context.
- Prose is 3-5x more sensitive than code. Gates on code alone hide things: use all three.

### 0104: NaN survives the int16 wire (`bench/nanwire.cu`, 2026-12-24)
- From the review: the block maximum skips NaN and the integer cast makes it 0. The scale of such a block is NaN now. Finite values unchanged. The test looks at the bits,
  `x != x` is not safe with `-use_fast_math`.

### Deployed: 0001-0104 (`ab148.sh`, 2026-12-24)
- Same settings and test as before: 98k prompt 305 -> **276 s (355 t/s)**, then 57.4 -> **64.4 t/s**, needle found, text md5 `fce3d510`; 6 prompts 70.1 t/s, 40 of 40
  varied requests, 12066 of 12206 MiB, at most 73 C. Live service after the start: 70.3 t/s, same texts.

### 0105: one launch per hyper-connection site in the 2-token round, +0.9 % (`ab149.sh`, `ab151.sh`, 2026-12-24)
- A site was four launches: AllReduce + hc_post + rms_norm, hc_down (+ scale + silu), hc_up, hc_pre. `kepler_hc_site_q8r<2>` does all of it, two blocks
  per SMX (512 threads, 64 registers, so the whole register file of the K40m), the blocks wait for each other at two grid-wide points (`kg_grid_wait`, counters in `KG_AR_DT_CTR_INTS`). Only for 2-token batches. `KG_HC_SITE=0` = old.
- Microbenches (`bench/hc/`), us per site, cold = other weights in between:

| | K40m | K40c |
|---|---|---|
| hc_down + hc_up as two launches -> one, 2 tokens, cold (`hcfuse.cu`) | 46.9 -> 43.4 | 42.6 -> 43.2 |
| whole site, cold (`hcsite2.cu`, both cards at once) | 67.3 -> **59.3-60.5** | same (they wait for each other) |
| whole site, warm | 62.5 -> **57.0** | |

- Outputs bit-identical. The pair alone gains nothing with 3 tokens; an L2 prefetch while waiting for the other card and 3-4 blocks per SMX on the K40c: nothing.
- Fused version first was slower than separate launches (55 vs 43 us): every warp read the 2 KB silu vector with plain global loads = an L2 hot spot
  (480 warps, 14 us). One uncached read per block into shared memory fixed it.
- Exchange through host memory inside a kernel (`arsmall.cu`): 2.9 us for flags only, ~5 us up to 1024 floats, 7.4-7.9 for 2048, 10-11 for 4096. A launch boundary adds ~3.5 us.
- Model: 6 prompts off / on / on / off 70.26 / **70.72 / 70.80** / 70.02 t/s, same texts. KLD on vs off 0.000000 (max 0.000055), same top 1 100 %. -6 MiB, 72 C at most.
- Profile per round at 1k: K40m 22.16 -> 22.08 ms with 789 -> 666 launches, K40c 21.53 -> 20.62 ms (less waiting in the AllReduce).
  With `GGML_CUDA_DISABLE_GRAPHS=1` the K40c flushes its pending AllReduce before the fusion, so a profile shows the old four launches there.

- Two contexts at once (review by another session): the site kernel of the target and a spinning kernel of the draft do not fit on the K40m together. No hang on
  our cards because both fit on the K40c (128K registers), but with nothing left. 0106 waits for a draft decode that nobody reads. A pair of K40m-class cards
  or a third spinning kernel would need more than that.

### Negative: hyper-connection chain split between the cards (`bench/hc/hcsplit.cu`, 2026-12-24)
- Today both cards compute the same hc_down / hc_up. Half the rows per card plus a small exchange: 46.5-47 us against 43.6 of the production
  pair. The bytes saved are worth less than the extra exchange. Per-warp 4-byte writes to host memory made it 56 us at first; one block has to collect them. Closed.

### Negative: MTP head A1 from the Colab pilot (`ab150.sh`, 2026-12-24)
- `pilot_head_A1_delta.zip` (sha256 checked) grafted onto the production Mix-33G, build 0105. t/s for code / English / Russian prompts:

| head, drafts | no thinking | thinking |
|---|---|---|
| stock, 1 | 81.2 / 72.4 / 71.7 | 76.8 / 72.5 / 71.7 |
| A1, 1 | 80.8 / 72.0 / 72.3 | 76.5 / 72.3 / 72.5 |
| A1, 2, limit 0.85 | 83.1 / 71.2 / 71.2 | 76.6 / 71.0 / 71.5 |
| A1, 2, limit 0.75 | 83.7 / 70.2 / 70.6 | - |
| A1, 2, always | **85.1** / 65.9 / 65.8 | - |
- One draft: the same as the stock head (stock repeated: Russian 71.6). Two drafts help code only, +2-5 %, and cost 1-9 % elsewhere. **Not in production.**
- A round is 24.2 ms with one and 32.5 ms with two drafts, so the second draft pays only when both are accepted with p > ~0.67. A cheaper 3-token verify would help every head.

### Correction: how much the KLD numbers can tell (2026-12-24)
- The sensitivity map on Colab finds that ANY tiny change in layer 0 gives KLD ~0.018-0.022 on its chat text: rounding is amplified through the expert selection.
  A difference below the floor of the same text and path is not a difference between formats.
- On our 6 x 2048 text the floor is at most 0.0056 (all production kernels and q8_0 K/V against the reference, above). So the Q4_K gate/up at 0.0185-0.0201 are real, but
  **0.0185 with the imatrix against 0.0196-0.0201 without is not an established gain.** Every KLD comparison of formats needs a replicate with flipped low bits next to it.

### 0107: expert kernels with x in registers and a shorter decode, +2.4 % (`bench/px.cu`, `ab152.sh`, `ab153.sh`, 2026-12-24)
- **The experts are bound by the number of instructions, nothing else** (`bench/moearith.cu`): with all weights in the texture cache the production kernels are only 5 % faster
  (iq4_xs GLU, 2 tokens, K40m: DRAM 93.0, L2 90.0, texture cache 88.0 us; loads alone 53.1). Better prefetching cannot win anything there.
- The SASS of the iq4_xs loop had 5.0 instructions per weight; 3.5 is the minimum for this decode. The rest was x (8 loads + 32 FADD per 4 rows), 64-bit addresses, and an
  AND 0x7777 that `__byte_perm` adds to every selector that is not a constant. Raw `prmt.b32` does not need it.
- New kernels (`kx_glu`, `kx_down`): the lanes hold all of x in registers and walk over the rows; q4_K / q5_K unpack the four 6-bit scales and mins of a lane at once.
  us per launch, 2 tokens, cold instruction caches:

| | K40m | K40c |
|---|---|---|
| iq4_xs gate + up (24 layers) | 98.4 -> **84.0** | 86.8 -> **81.7** |
| q4_K gate + up | 79.3 -> **72.7** | 71.7 -> **68.1** |
| q4_K down | 51.1 -> **42.8** | 45.3 -> **39.5** |
| q5_K down | 63.1 -> **52.8** | 57.4 -> **48.8** |

- One token: -10 to -17 % as well. down is bit-identical. The GLU sums in another order; its error against a double reference is the same as before
  (iq4_xs 7.9e-5 relative, from the float bias; q4_K 2.6e-6). KLD on vs off 0.0039 on 6 x 2048 tokens, **at the noise floor** (below).
- 6 prompts off / on / on / off: 70.85 / **72.67 / 72.48** / 70.91 t/s; the texts differ (rounding), so compare **ms per round: 24.8 -> 24.0 (-3.1 %)**. `KG_XREG=0` = old.
- Tried on the way, 2 tokens, K40m (production 92.9 us, x in registers + raw prmt 77.2):

| decode | us |
|---|---|
| texture lookup of a byte -> two weights | 105.6 |
| the same table in shared memory | 128.5 |
| weights through ld.cg instead of the texture path | 89.1 |
| blocks that walk over all experts instead of one | 83.2 (4 rows) / 86.6 (2 rows) |
| the same with the next weights prefetched | 95.9 |

### Noise floor of our KLD text (`ab154.sh`, 2026-12-24)
- 268 weights of the down experts of layer 0 changed by one code step, 6 x 2048 tokens, 2-token batches: **mean KLD 0.0043 +- 0.0002**, median 0.00044, maximum 0.42, same
  top 1 97.9 %. A pure rounding change (0107 on / off) 0.0039, median 0.00037. So on this text and path a mean below ~0.005 says nothing.
  The mean is 10x the median: the floor sits in few tokens, and the median separates better.
- Q4_K gate/up in layers 0-23 (0.0185-0.0201) is ~4x above it and real.

### 0106: wait for a draft decode that nobody reads (2026-12-24)
- See the last point of 0105. One `llama_synchronize` in rounds without a draft; rounds with a draft are synced by the sampling anyway. No speed difference in `ab152.sh`.

### K/V in pinned host RAM for contexts past 100k, step 1 (`bench/pinkv.cu`, 2026-12-24)
- Idea of the second session: keep the K/V of the sparse attention in host RAM and read only the ~2051 selected cells (544 bytes per cell, layer and card).
- Zero copy from the kernel, both cards at once: 201 us for one query, **393 us for two** (5.6 GB/s per card); 186 / 365 us with one card alone. Gathering into VRAM on the
  way +1 %. From VRAM 13 / 20 us. It is pure PCIe bandwidth, block sizes make no difference.
- ~+3.8 ms per round for 10 layers (+16 %), ~+2.7 ms with the union of the two lists (estimate). Not measured: next to the AllReduces of a running round.
  A split (newest ~100k in VRAM, older in RAM) would cost less; it depends on how old the selected cells are. Not planned now (owner: speed first).

### 0108: q8 matrix groups with the addresses in registers, +0.8 % (`bench/q8adr.cu`, `ab156.sh`, 2026-12-24)
- `kepler_gemv_q8r_t2_multi` (33 launches, the second largest item on the K40m) worked out the address of every read from the row number, the grid and the matrix table. Now matrix
  index, base and end stay in registers and move by a constant step. Outputs bit-identical. us per launch, cold instruction caches:

| rows, tokens | K40m | K40c |
|---|---|---|
| 6144 + 32, 2 | 77.8 -> **72.1** | 72.0 -> **66.0** |
| 6144 + 32, 3 | 95.2 -> 85.7 | 83.1 -> 72.4 |
| 4096 + 256 + 256, 2 | 61.1 -> 56.7 | 57.3 -> 53.3 |
| 4096 + 256 + 256, 3 | 76.1 -> 68.9 | 65.9 -> 58.2 |
| both, 4 | -1 to -2 % | -1 to -2 % |

- 2 tokens on the K40m need 80 instead of 89 registers now if 6 blocks per SMX are asked for; with the old limit of 4 it was slower than before.
- Model, libs of 0107 / 0108 / 0108 / 0107: 73.14 / **73.68 / 73.74** / 73.09 t/s, 23.9 -> 23.7 ms per round, same texts, KLD 0.000000, same top 1 100 %.
- No gain: the same change in the single matrix kernel `kepler_gemv_q8r_t2` (the compiler already does it there); a decode bias like in the experts for dense q8; a clamp
  for the last row (costs more than it is worth, the row counts are multiples of 8 and the launcher checks that).
- `test-backend-ops` MUL_MAT_ID on the K40m with `KG_XREG=1` and `0`: all k = 256 cases pass (0107).

### 0109: hyper-connection site, less work before the first barrier, +0.8 % (`bench/hc/siteadr.cu`, `sitephase.cu`, `ab157.sh`, 2026-12-24)
- Clock readings inside the kernel (56 us, both cards): exchange ~7, sum + norms 4.5, **writing the norm output 4.8**, hc_down 17 (13.5 in the blocks with one round less),
  barrier 2.2, hc_up 14. While the two exchange blocks work, the other 28 wait.
- In the 4.8 us every one of the 512 threads added up the same 64 numbers of shared memory. Now one thread per stream does it; the hc_post output is written after the other
  blocks are released; the two exchange blocks get the short end of the rows; the addresses stay in registers.
- Per site, both cards, cold: 59.9 -> **56.3 us** (warm 56.3 -> 53.8), outputs bit-identical. The kernel spills 8 bytes, inside the 64 registers it must keep.
- Model, 0108 / 0109 / 0109 / 0108: 73.74 / **74.38 / 74.42** / 73.86 t/s, 23.7 -> 23.5 ms per round, same texts, KLD 0.000000.
- No gain: residual and gamma loaded before the exchange (+0.4 / +2 us); the last 20 rows one per block instead of two (+2 us).
- nvcc 11.8 miscompiled a `for (bool more = true; more;)` loop there: the blocks that skip the exchange never entered it. A counted loop is fine.

### Negative: exchange without flags (`bench/hc/artag.cu`, 2026-12-24)
- Idea: every float4 carries 3 floats and the number of the exchange, the reader polls the data itself; no fence, no flags. Loop inside a kernel, 512 threads, us:

| floats | flags (today) | tagged data | one flag per warp |
|---|---|---|---|
| 256 | 4.9 | **3.4** | 4.4 |
| 1024 | 5.5 | **4.5** | 4.8 |
| 2048 | 7.4 | 7.0 | 6.6 |
| 4096 (ours) | 10.1 | 10.5 | **9.2** |

- Our exchanges have 4096 floats: polling the data eats the read bandwidth it wants to save. One flag per warp would be ~0.05 ms per round, but it changes a protocol that
  plain and fused kernels share. Not taken. Worth remembering for small payloads.
- Polling loops in CUDA C: both nvcc and ptxas drop a loop around `ld.global.cv` (the load counts as constant inside the loop). It has to be `ld.volatile.global`.
  The first runs looked 2 us faster only because nobody waited.

### Deployed: 0001-0109 (`ab158.sh`, 2026-12-24)
- Same test as for 0104: 98k prompt 276 s (355 t/s, unchanged), then 64.4 -> **68.9 t/s**, needle found, text md5 `eaff77f4` (0107 rounds differently); 6 prompts
  70.1 -> **74.5 t/s**, 40 of 40 varied requests, last one 68.8 t/s, 12063 of 12206 MiB, at most 73 C. Live service after the start: 74.4 t/s, same texts.

### Instruction audit after 0109: what is left in the kernels (2026-12-24)
- Instructions of the inner loop, and how many of them are the decode + FMA that cannot go away:

| kernel (K40m, 2 tokens) | loop | decode + FMA | ms per round |
|---|---|---|---|
| hc_site, down / up part | 265 / 233 | 128 / 128 | 3.6 |
| iq4_xs gate + up | 337 | 194 | 2.0 |
| q4_K gate + up | 541 | 288 | 1.1 |
| q4_K down / q5_K down | 265 / 345 | 144 / 144 | 1.0 / 0.8 |
| shared expert gate + up (q8) | 238 | 128 | 0.6 |
| q8 narrow | 144 | 64 | 0.5 |

- What is left around it is shuffles, sums over the warps, nibble masks and scales. One full pass over all of them would give ~1-2 % per round, each piece below 0.3 %.
- One thread per stream for the norm sum (the gain of 0109) in the separate exchange kernel `kg_ar_hc_post_rms_norm_f32` (`bench/hc/arnorm.cu`): 20.4 -> 20.0 us with
  2 tokens, ~0.005 ms per round. Not taken.
- Scorer of the target sketch (0.42 ms per round, PLAN 20a): `POPC` has the AND built in, so a carry-save adder costs 5 LOP plus the ANDs it needs separately (~1.6 clocks)
  and saves one POPC (1 clock). A loss on paper, closed without a run.
- Lossless repack of the experts: the nibble masks stay (same size), only the 6-bit scales could be stored as bytes: 40-60 of 265-541 instructions at best, and the bytes for it
  are not there. Closed.

### Sensitivity map of the expert groups (Colab, second session, 2026-12-24)
- `research/2026-12-24-sensitivity-map.md`: 98k tokens of code / English / Russian, paired. No group is free, and the groups do not add up (sum 0.0557, full mix 0.0249).
- Cheapest bits with a clear cost: **down 32-39 Q5_K -> Q4_K, -268 MB, KLD +0.0016**. gate/up 24-39 -> IQ4_XS costs less KLD but the NLL on real text gets worse.
- Q4_K instead of IQ4_XS in gate/up 0-23 gains only ~0.0008 per 134 MB. The current mix is close to balanced. Speed not measured.

### Neutral: hc_post + norm in one kernel for prompt batches (`bench/hc/mkpp.py`, `ab159.sh`, 2026-12-24)
- Bench at 1024 tokens, K40m / K40c: hc_post 0.303 / 0.309 + norm 0.280 / 0.283 ms -> one kernel **0.442 / 0.448 ms**, bit-identical. 78 calls would save ~11 ms per
  1024 tokens = 0.4 %; the old estimate of 40-60 ms was wrong, only one of four passes over 32 MB goes away.
- In the model some calls cannot use it: the norm output lies on x, and another block may not have read x yet. pp4096: new 398.0, old 399.1 t/s (4 runs each): nothing. Dropped.

### The limit of captured graphs costs two drafts 1.3 % (`ab160.sh`, 2026-12-24)
- 0076 keeps at most 120 captured graphs per card. With one draft that is enough during decode. With `--spec-draft-n-max 2` and the length rule of 0098 the working set is
  larger, so graphs are dropped and captured again all the time. Stock head, 32k context, second pass of the 6 prompts, same texts:

| | graph captures per pass (K40m) | t/s | ms per round | VRAM K40m / K40c |
|---|---|---|---|---|
| 1 draft, limit 120 | 2176 | 74.37 | 23.5 | 11495 / 11497 |
| 2 with the rule, limit 120 | 5881 | 73.35 | 24.8 | 11520 / 11523 |
| **2 with the rule, no limit** | **1602** | **74.30** | **24.5** | 11847 / 11851 |
| always 2, no limit | 1460 | 67.83 | 31.4 | 11703 / 11705 |

- So part of the "a change of the length costs extra" of 0098 is explained. Without the limit two drafts reach one draft, with the stock head. +330 MiB do not fit at 100k context.

### 0110: part of the weight bytes converted by the I2F pipe, no measurable gain end to end (`bench/mkmix.py`, `bench/cvt.cu`, `ab161.sh`, `ab163.sh`, 2026-12-24)
- Idea: Kepler converts integers (I2F) in another pipe than byte permutes (PRMT). `I2F.F32.U8 Rd, Rs.Bk` takes a byte directly, but only for
  `bfe` + `cvt` in PTX inline asm; from C++ ptxas adds a PRMT or BFE and the gain is gone.
- Bench (cold, K40m / K40c): iq4_xs GLU 87.2 -> 77.9 / 85.0 -> 75.3 us with 4 of 8 weights through I2F; q8r multi 2 of 4: -1..-2 %, bit-exact.
  Slower: q4_K, q5_K, and the 512-thread q8r kernel on the K40m (71.9 -> 74.9 us, 52 calls), so these stay as they were.
- A cubic polynomial instead of the iq4_xs codebook lookup: no gain.
- Model: 74.27 / 74.45 (old) against 74.34 / 74.50 t/s (new), pp4096 399.6 vs 397.9: a tie, although the profile shows -0.23 ms per round.
- KLD against 0109: mean 0.0064 +- 0.0004, median 0.0017, same top-1 96.8 %. Only the order of additions in iq4_xs changed, but this is above the
  usual floor of two equal builds (mean 0.0043, median 0.00044). Kept at the owner's word. Later (`ab178.sh`): both are equally far from an independent reference, so it is only another rounding.

### Negative: the graphs of a pass collected into few CUDA graphs (`bench/0112-merged-graphs.diff`, `gmem.cu`, `gmem2.cu`, `ab164.sh` - `ab169.sh`, 2026-12-24)
- Every AllReduce cuts the pass, ~80 captured graphs per batch width. Tried: the AllReduce as an ordinary node inside one capture.
- **Memory:** the driver needs memory per kernel (21-66 KiB), not per graph (30-80 KiB for one more cut). One width is ~62 MiB; merging returns ~6 MiB.
- **Speed** (no limit, t/s): whole pass in one graph 74.3 against 74.9 split; pieces of 2 / 4 / 8 / 20 segments 74.46 / 74.77 / 74.93 / 74.14 against 74.88 split.
  With capture and launch in turn on both cards, one 1500-token answer each: split 69.60 / 69.14, 8 segments 70.10 / 69.87, all 69.27: at most +0.8 % in two pairs. Dropped.
- A graph boundary costs ~3.4 us (81 -> 284 graphs: +0.70 ms per round), but a merged graph makes the GPU wait for the host.

### Negative: captures only for the batch widths in use (`bench/0112-selective-capture.diff`, `ab170.sh`, 2026-12-24)
Room for a capture only from a graph unused for 1 s, otherwise the graph runs without a capture. Two passes of 6 prompts each:

| | t/s | MiB | device 0: direct / captured / replayed |
|---|---|---|---|
| n-max 1, limit 120, old rule | 74.56 / 74.63 | 11497 | 11377 / 4571 / 278964 |
| n-max 1, limit 120, new rule | 74.53 / 74.55 | 11495 | 27462 / 3370 / 264080 |
| n-max 1, limit 200, new rule | 74.56 / 74.61 | 11551 | 10701 / 3401 / 280810 |
| n-max 2, limit 120, new rule | 72.89 / 73.33 | 11523 | 37695 / 4204 / 236629 |
| n-max 2, limit 200, new rule | 73.27 / 73.72 | 11580 | 17846 / 5489 / 255193 |
| n-max 2, no limit | 73.43 / 73.93 | 11957 | 10317 / 4237 / 263974 |

- Target passes by width at n-max 2 (last count, built + reused): 1 token 16, **2 tokens 3152, 3 tokens 220**, 4 tokens 36. The rule for the draft length takes the
  second draft in ~6 % of the rounds (1.06 drafted per round), so the graphs are not what holds n-max 2 back: the price of a 3-token pass is.
- The +330 MiB are mostly old generations of the same widths: a rebuilt graph leaves its captures alive for up to 10 s.

### 0111: server abort when a prompt is sent again after a long answer (`bench/crash2.sh`, `bench/crash2.py`, 2026-12-24)
- Found by `ab169.sh`, **production 0109 has it**: `failed to remove sequence 0 with p0=6, p1=-1`, the whole server aborts (systemd starts it again after 30 s).
- Needs: a prompt chunk of up to 8 tokens before a checkpoint, a prefix whose length is not a multiple of 4, and an answer of more than ~768 tokens after it.
- Cause: the merged catch-up of the MTP head keeps batches of up to 8 tokens back. A checkpoint taken then holds a draft context without them. The rollback later
  needs the raw indexer keys of the incomplete pool, which the ring of the draft context (768 rows) no longer has.
- Fix: decode these tokens before a checkpoint, a prompt cache entry or a slot file is written. And a draft context that cannot be cut is cleared instead of
  aborting (only the drafts get worse). Both parts tested separately: 13 requests with every remainder by 4, chat with a repeated and an edited turn. 74.1 t/s, unchanged.

### 0112: hyper-connection site kernel for 3 and 4 tokens (`bench/hc/mksite3.py`, `bench/hc/run3.sh`, `ab171.sh`, 2026-12-24)
- 0105 fused the site for 2 tokens only. 3 and 4 tokens need ~120 registers per thread: one block of 512 threads per SMX on the K40m, two on the K40c.

| us per site, cold, both cards | 3 tokens | 4 tokens |
|---|---|---|
| three kernels (before) | 77.9 | 91.6 |
| one kernel, 1 block per SMX (K40m) / 2 (K40c) | **66.6** | **76.7** |
| one kernel, 2 blocks per SMX on both, spills | 101.5 | 206 |

- Bit-identical. Server, always two drafts: 30.9 -> 30.4 ms per round, 67.92 -> 68.92 t/s, same texts.
- Two drafts still lose: a 3-token round costs 29.4 ms against 23.0. Threshold of the second draft (`KG_MTP_ADAPT`, no graph limit) 0.85 / 0.75 / 0.65 / 0.55:
  73.45 / 73.87 / 72.38 / 71.78 t/s, one draft 74.93.

### 0113: larger steps of n_kv for decode, +3.4 % (`bench/round-log.diff`, `ab172.sh` - `ab178.sh`, 2026-12-24)
- Found while looking for the price of a changed batch width: the mean of the ordinary rounds was 23.0 ms, the server reported 23.3 (n-max 2: 23.6 and 24.3). The rest was a
  few rounds of 75-95 ms. In them the graphs were built and captured again.
- Cause: n_kv grows in steps of 256 cells and the pool list of the indexer in steps of 64 pools (also 256 tokens), at slightly different tokens. Each step makes the
  graphs of every width invalid: twice per 256 tokens, for the target and each width of the draft context. Not a fixed price per request, as assumed first (ab172).
- Now: batches of up to 8 tokens pad n_kv to 1024 cells, and the pool count follows from n_kv, so both change at once.

| t/s (ms per round) | 6 x 256 tokens | 6 x 1200 tokens |
|---|---|---|
| step 256 (before) | 74.72 (23.3) | 73.75 (23.3) |
| step 512 | 76.70 (22.7) | 74.58 (23.1) |
| **step 1024** | **77.27 (22.7)** | **75.26 (22.9)** |
| step 2048 | 77.25 (22.8) | 75.27 (23.0) |
| step 1024, n-max 2 | 75.45 (23.6) | 74.19 (23.6) |

- Part of the gain in t/s is luck with the texts (acceptance 74.7 -> 75.3 %); the time per round says +2.6 % and +1.7 %.
- First version: 2048 was slower than 1024 (75.67 / 73.78). With one pool more than the selection takes (512 pools = 2048 cells) the top-k has to run. Now the pool count stays at n_kv/4
  and the step comes 8 cells early.
- Quality: the added cells are masked, only the order of the additions changes. Distance to an independent reference (0109 kernels, prompt path `-ub 256`, 4 chunks, `ab178.sh`):

| | mean KLD | median | same top-1 | PPL (reference 7.347) |
|---|---|---|---|---|
| 0109 kernels, step 256 | 0.0061 +- 0.0003 | 0.00146 | 97.0 % | 7.329 |
| 0112, step 256 | 0.0063 +- 0.0003 | 0.00152 | 97.3 % | 7.336 |
| 0113, step 1024 | 0.0062 +- 0.0003 | 0.00145 | 96.9 % | 7.345 |

  All the same, so neither 0110 nor 0113 costs quality. The same build twice gives KLD 0.

### Full production test of 0110-0113 (`ab177.sh`, 2026-12-24)
77.15 t/s, 22.7 ms per round (0109: 74.4 / 23.5); pp4096 396.8; 98056-token prompt 277 s (354 t/s), then 68.6 t/s, needle found; 13 repeated prompts and 40 varied requests without an
error; at most 12063 of 12206 MiB, 73 C. One kernel spills: `kepler_hc_site_q8r<2, 2>`, 8 bytes, known since 0109.

### 0114: wait for short catch-up decodes of the draft head (`ab179.sh`, `bench/imgloop.py`, 2026-12-24)
- Found by reading, never seen: since 0112 the site kernel for 3 or 4 tokens needs ~120 registers per thread. One block fills a K40m SMX (61440 of 65536), two fill one of the K40c.
  A kernel of the draft context that waits for the other card keeps its registers. If one of these waits on card A and the target kernel fills card B first, both wait forever.
- 0105/0106 excluded this for the normal rounds: they are synced by the sampling or by the extra wait. Left was the catch-up after a prompt batch of more than 8 tokens: nobody reads
  its output. If its last ubatch has 1-8 rows and the next target batch 2-4 tokens, both can meet. That needs an image followed by a few text tokens: after text the server saves a checkpoint, which syncs.
- Test: 5 image sizes (two of them leave a tail of 2 and 4 rows, one 8), 0-5 words after the image, twice. 0113: 60 of 60 fine. So the hang is possible on paper, but it did not happen here.
- Now `llama_synchronize` on the draft context after a catch-up decode whose last ubatch has <= 8 rows. Same 60 of 60, head_test 76.98 t/s (0113: 77.15), repeated prompts fine. Free in the normal rounds.
- Without this patch `KG_HC_SITE=2` avoids the case.

### Closed: rounds without a draft after an unsure token (A6: `ab180.sh`, `ab181.sh`, `bench/draft-gate.diff`, `bench/gatesim.py`, 2026-12-24)
- Price of a round (median, 256-token answers): head + 2 tokens 22.6 ms, head + 1 token (draft dropped) 18.5 ms, 1 token without the head 17.0 ms (its rows wait for the next draft).
  At ~13 ms per token a verification pays from an acceptance of 0.31, head and verification together from 0.42.
- Log of 5855 rounds (6 texts, 256 and 1200 tokens), acceptance by the probability of the drafted token: < 0.20: 0 of 20; 0.20-0.25: 0.25; 0.25-0.40: 0.30-0.33; 0.40-0.50: 0.35; 0.5-0.6: 0.54; > 0.97: 0.98.
  So the unsure drafts are just at the break-even point, and only 1.3 % of the rounds are below 0.25. Simulated gain: at most +0.15 % (limit 0.40), under the noise of an A/B.
- Skipping the head as well needs a signal from before the head. The probability of the target's own last token is a bad one: even at p < 0.25 the next draft is accepted in ~0.6 of the cases. Every limit loses (-0.05 % at 0.20, -1 % at 0.40).
- Not built. A gate would only matter if the verification of a second token became dearer.

### Closed: the producer writes its AllReduce partial to host memory itself (A7: `bench/hc/arepi.cu`, `bench/ar-early-staging.diff`, ab182, ab183, 2026-12-24)
- Bench: data written by the GEMV that makes it, flags by the consumer: -1.6 us per exchange of 2 tokens. Flags by the producer too: no further gain. Rows collected into one write per block: much worse.
- In the model, as a branch at run time in all `q8r_t2` and narrow kernels: 76.86/75.94 and 76.61/75.45 t/s (short / 600 tokens) against 77.19/76.35 for 0114: **-0.6 %**, texts identical.
  Off by its switch it is just as slow (76.57/75.36), so the cost is the larger kernels and their extra arguments, not the exchange.
- Left undone: separate template variants only for the real producers (wo, ssm_out, the MoE tail). At best ~0.3 %.

### 0115: router and top-8 inside the site kernel, and all sites fused (A8: `bench/hc/mksiter.py`, ab184-ab187, 2026-12-24)
- For 2 tokens the MoE router with its top-8 is now a third phase of `kepler_hc_site_q8r` (after a grid-wide wait, the first weights are loaded before it).
  Bench: site + router in two launches 76.1-76.6 us, in one 71.8-72.0 us, outputs bit-identical. `KG_SITE_ROUTER=0` switches this part off.
- The first version was a tie (77.20/76.67, 77.17/76.13 against 77.22/76.11, 77.25/76.11): a trace (`bench/site-trace.sh`) showed only 33 of 40 routers and 66 of ~80 sites fused.
  At 12 sites (layers 0, 3-6, 38, 39) the graph allocator puts the output of HC_PRE on the input of hc_up, and the overlap check refused them: five launches instead of one.
  One more wait before HC_PRE writes makes that safe; now 79 of ~82 sites are fused.
- **78.05/76.61 and 77.88/76.47 t/s against 77.37/75.90 and 77.15/75.60: +0.9 %**, 22.5 against 22.7 ms per round. Memory -6 / -2 MiB.
- Texts differ from 0114 (the 12 sites now sum in another order), and are the same in every run of 0115. KLD to the independent reference 0.00570 (0114: 0.00617), PPL 7.338 (7.345; reference 7.340).
  0115 against itself 0.000000, also with `KG_SITE_ROUTER=0`: the router part is exact and there is no race.
- Production test (ab187): pp4096 398.3 t/s, head_test 77.83 t/s, 13 repeated prompts, 98k prompt 352 t/s with the needle found and 69.6 t/s after it, 40 of 40 varied requests, 30 of 30 images; at most 12062 MiB, 72 C.
- Not done: the router phase for 3 and 4 tokens; three sites that still are not fused.

### 0116: a chat turn keeps the checkpoint it was restored from (A18: `bench/turns.py`, ab188, ab189, 2026-12-24)
- The planned checkpoint before the trailing `<think>` is **not needed**: the server already makes one 4 tokens before the end of the prompt, which is just that place.
  4 turns with a 4.4k first message, thinking on, only the answers sent back: turn 2 reuses 4462 of the 4466 old prompt tokens and processes 85 (the new message), turn 3 125, turn 4 22.
- The trace showed something else: after every restore the server read the same state back (70 MiB) and replaced the checkpoint with an identical one. Now it is kept.
  Turns 2-4: 1.11 / 1.22 / 0.70 s -> 1.02 / 1.13 / 0.61 s, a repeated prompt 0.18 -> 0.10 s; the same answer lengths.

### 0117: fewer catch-ups of the head during suffix drafts, pause after a miss (A19: `bench/samload.py`, `bench/samsim.py`, `bench/sam-log.diff`, ab189-ab191, 2026-12-24)
- Prices from the round log: suffix round with 1 / 2 / 3 drafted tokens 20.8 / 26.7 / 33.2 ms, head round 23.4 ms, but 27 with 1-3 rows waiting, 30 with 5-12 rows waiting, 33 with ~20, 40 with ~55, 51 with ~110.
  The head could put off 16 rows at most, so 181 of 245 series of suffix rounds ended after exactly three rounds with an expensive head round.
- Limit of the waiting rows 16 / 32 / 64 / 120 (ab190, same texts): rename 106.5 / 111.4 / 113.5 / **114.8** t/s, copy 104.0 / 108.7 / 111.6 / **112.3**. Memory unchanged. 120 is the new default (`KG_MTP_DEFER`).
- Simulator on the logged texts (11 requests: code edits, JSON, prose, 24k prompts; it gives 108 and 116 t/s where the rig gives 106.5 and 114.8). The guards of the plan:
  other minimum match (6-32): -0.3..+0.2 %; no second try of a rejected continuation: +0.2 %; larger minimum at long context: -0.04 %; pause after a miss, doubled each time: +0.24 %, **all of it from JSON (+2.5 %)**.
  A gate against a confident head has nothing to win: a suffix match of 16+ is right in 87-100 % of the cases, and shorter ones start few rounds.
- Built: the limit and the pause (16 tokens, then 32, ... up to 256; `KG_MTP_SAM_PAUSE=0` = off).
- ab191, same binary, new against old rules: rename 112.4 / 104.3, comments 105.2 / 97.8, JSON 86.0 / 81.1, long edit after 24k 103.0 / 96.8 t/s; prose and explanations equal within 0.5 %, refactor +1.8 % with another text.
  All 11 requests **83.5 / 81.6 t/s, +2.3 %**. head_test (no suffix hits) 77.64 t/s. 13 repeated prompts and 40 varied requests fine, at most 12058 MiB, 73 C.
- Production test of the clean build (ab193): pp4096 399.9 t/s, head_test 77.89, rename 114.4, copy 111.9, 98k prompt 354 t/s with the needle found and 69.7 t/s after it, 13 repeated prompts, 40 of 40 varied requests, 30 of 30 images; at most 12059 MiB, 76 C (sampled every few seconds).
- Most texts are identical, some differ after a few hundred tokens: verification batches of another width round differently, as before.

### Closed: other cuBLAS algorithms, write-combined exchange memory (A10, A11: `bench/gemmalgo.cpp`, `bench/hc/arsmall.cu`, 2026-12-24)
- `cublasGemmEx` refuses all 25 algorithms on both cards with status 8 (architecture mismatch), so there is no choice besides the plain SGEMM. The K40c stays 19 % slower at 2048 x 2048 (3.02 against 2.53 ms); it is faster at most other shapes and waits for the K40m anyway.
- Exchange buffer from `cudaHostAllocWriteCombined`: the same times for 0-16 KB, in a loop (5.54 / 5.54 us at 4 KB, 7.41 / 7.44 at 8 KB) and with a launch per exchange (9.6 / 9.5, 11.2 / 11.1 us; noise 0.3 us).

### Closed: suffix drafts of 5 or 7 tokens on long copies (A22: `bench/sam-long-drafts.diff`, ab192, 2026-12-24)
- Idea: while the cursor of the suffix automaton stays locked on, verify 6 or 8 tokens at once; ~6.5 ms per further token (the price from 2 to 4 tokens) would give 7.4 instead of 8.3 ms per token.
- Measured, rename / comments / copy: at most 3 drafted 114.7 / 105.6 / 112.1 t/s, 5: 88.0 / 83.3 / 86.1, 7: 93.2 / 87.8 / 91.4. Same texts, everything accepted.
  An 8-token verification takes ~80 ms, not ~59: the narrow kernels (hyper-connection site, experts, router) end at 4 tokens and the rest of the path is that of a prompt batch.
- `n_rs_seq` 5-7 costs nothing in normal rounds (77.2-77.6 against 78.0-78.2 t/s, near the noise) but +65 MiB per card.
- Only worth another look with 8-column versions of all narrow kernels: a lot of work for copies alone.

### Where the time of a prompt goes (ab194, `bench/kprof3.cpp` + `bench/proftop.py`, 0117, 2026-12-24)
- ms of GPU time per 1024 tokens at depth 4k-8k (K40m / K40c), about 2683 of 2850 ms busy: MoE GEMM `kepler_mmid_gemm` 799 / 615, cuBLAS 780 / 722, attention with a dense
  mask 636 / 453, delta net 173 / 168, shared-expert tail 38 / 31, q8_0 row dequantisation 36 / 38, RMS norm 28, hc_pre 25, hc_post 24, QSA index 17 / 16, all others below 16 each.

### 0118: cell lists for prompts from 4096 cells on (ab195-ab197, 2026-12-24)
- The sparse attention may read only the selected cells or use a dense mask. Up to now prompts took the dense path up to 4x the number of selected cells.
- Depth sweep, t/s, dense / lists: 3072 cells 389 / 385, 4096 371 / 386-392, 6144 344 / 391. Limits now: 256 tokens and more 1.9x (4096 cells), 5-255 tokens 4x as before, decode 2.9x (6144 cells; tie at 5120, +0.7 % at 6144).
- **pp8192 371 -> 395 t/s (+6.3 %)**, pp4096 equal. KLD to an independent reference: wikitext 0.0067 old / 0.0066 new, code 0.0015 / 0.0013: same quality.

### 0119: delta net kernels for prompts (A17 first half: `bench/gdnpp.cu`, ab198, 2026-12-24)
- The recurrence stays exact and token by token. Not the chunked WY form of the plan: rows are spread over lanes (8 columns x 4 rows each, 2 warps per block) and the state stays in registers for the whole batch.
- Kernel 5.75 -> 1.88 ms per layer and 1024 tokens (K40m), 1.90 (K40c), error to the CPU 1e-6, no spills. Used from 32 tokens on with one sequence (`KG_GDN_PP`, 0 = off).
- **pp512 344.7 -> 359, pp4096 401 -> 420, pp8192 395 -> 413 t/s (+4.5 %)**. Server: 8969 tokens 25.26 -> 24.59 s, 24k prompt 372 t/s, needle found. Op test 94 of 94 (also forced from 1 token), KLD 0.0070 old / 0.0067 new.
- In the server the state replay keeps the norms and scales as separate nodes, so the gain there is a little smaller.

### Server against llama-bench on prompts (ab199, `bench/ppsrv.py`, 16000 tokens, 2026-12-24)
- t/s on the second pass of a text: no MTP head 411 (same without checkpoints), head with `--spec-draft-n-ubatch` 128 / 512 / 1024: 388.6 / 394 / 396 (11469 / 11577 / 11729 MiB at `-c 32768`); llama-bench 399.5.
  So the head costs ~5.5 % and nothing else is lost. 128 stays: at 100k context the memory is needed.
- The first pass of a new text takes 1.6-2.5 s longer (~6 %): n-gram rows from the SSD. This corrects "~1 % of disk reads" in the entry on PLAN 14, whose texts were mostly in the page cache already.

### A16 closed without code: temperature > 0 (2026-12-24)
- Greedy against probabilistic drafting at temperature 0.7 is within the noise (ab121), and with one draft token block verification accepts exactly what token verification accepts.

### 0120: n-gram rows of a prompt read ahead (`bench/ppcold.py`, ab200, 2026-12-24)
- The table is 10.7 GiB on the mapped file, 16 random rows of 72 bytes per token. 1024 tokens of new text: 0.17-0.25 s of SSD time (`bench/fio_rows.py`, ~80k reads/s), and the GPUs waited for it.
  Now a thread of the server queues the reads of the next 2048 prompt tokens while the current batch runs (`KG_READ_AHEAD`, 0 = off).
- 12000 tokens each, page cache dropped before the start, s: first text 33.60 / 33.62 -> 32.89, the next three 31.48 -> 31.16 (mean), cached text 31.14-31.35 in all runs; same answers. 8192 ahead: no better.
- So about 1 % on new source code, 2 % on the first text after a start: C++ repeats many n-grams, the four texts read 525, 184, 58 and 151 MiB.
- `madvise` on rows that are already cached costs 10 ms per 1024 tokens (0.4 %), left as it is.

### 0121: grouped expert GEMM with larger blocks and a path for narrow tiles, prompts +7..9 % (`bench/mm3/`, ab201-ab203, 2026-12-24)
- `kepler_mmid_gemm` was the largest kernel of a prompt (799 / 615 ms per 1024 tokens). Taken apart on the K40m, ms per 256 tiles of 2048 x 256: 4.42 with one column, 4.53 with 16, 6.31 with 32, 9.65 with 64.
  Almost half does not depend on the columns: weights through shared memory, two barriers per step. Loads cost 0.5, the dequantisation 0.5.
- Blocks of 128 rows x 256 threads (24 KB of shared memory): 16 instead of 12 warps per SM on the K40m, x gathered once for twice the rows.
- Tiles of up to 16 columns: weights stay in registers, only x goes through shared memory, one barrier per step.

| ms per 256 tiles, gate/up iq4_xs | 1-4 columns | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| K40m | 4.45 -> **2.15** | 4.49 -> 2.61 | 4.53 -> 3.88 | 6.33 -> 5.66 | 9.66 -> **8.40** |
| K40c | 3.45 -> 1.87 | 3.45 -> 2.11 | 3.47 -> 3.45 | 4.88 -> 4.90 | 7.71 -> 7.55 |

- **pp512 360 -> 393, pp4096 420 -> 450.5, pp8192 413 -> 440.5 t/s.** The per-token GEMV now stops at 64 tokens (`KG_ID_GEMV_MAX`, was 256): **pp128 224 -> 250, pp192 243 -> 298, pp256 268 -> 347 t/s**; 32 and 48 as limits are slower at 32-48 tokens.
- Server, 16000 tokens: 388.8 -> **420.4 t/s** (the draft head gains too, it works in batches of 128); 24k prompt fine, needle found.
- Op test 1562 of 1562 on both cards with every batch forced through it; full tiles bit-identical, narrow ones 1e-6. KLD to a reference with other batches: wikitext 0.0062 old / 0.0069 new (0119 gave 0.0067-0.0070 there), code 0.0015 / 0.0015.
- In the profile: 799 -> 641 ms (K40m), 615 -> 550 (K40c).

### 0122: cells of the sparse prompt attention loaded ahead, +3.2 % (`bench/qp3/`, ab204, 2026-12-25)
- After 0118 the list kernel runs from 4096 cells on: 353 ms per 1024 tokens on the K40m, 192 on the K40c. Only 16 of its warps fit an SMX on cc 3.5 (125 registers), 1.7 instructions per clock against 3.1: they wait for the cache.
- Each cell is now loaded one group of 4 cells earlier, into the registers the decoded cell leaves; the list itself goes through shared memory.
- 1024 queries x 2051 cells: **34.6 -> 23.7 ms on the K40m**, 18.9 -> 16.5 on the K40c, bit-identical. ptxas spills 11 words outside the hot path; three variants without them were not faster, and running sums in shared memory were slower (30.0).
- **pp8192 436.5 -> 450.5 t/s**, KLD against 0121 0.000000.

### 0122, full production test passed (`bench/ab205.sh`, 2026-12-25)
- Clean build. pp4096 453.8 t/s, six prompts 77.8 t/s, 13 repeated prompts, **98k prompt 236 s = 416 t/s** (0117: 277 s, 354), needle found, 68.6 t/s after it. 40 of 40 varied requests, turns 1.08 / 1.25 / 0.64 s.
- Edits of code: rename 114.2, comments 105.5, copy 111.0 t/s; 30 of 30 images; at most 12059 MiB and 73 C.

### 0123: own kernel for the sparse attention of a decode batch (`bench/qd1/`, ab206, ab207, 2026-12-25)
- The tile kernel took 131 + 12 us per layer on the K40m for 2 queries over 2051 cells. The kernel of the prompt batches (0122: 4 heads per warp in registers, loads one group ahead) now takes the few queries of a decode batch too:
  the cell list is split over 8 blocks per SMX, a second kernel adds the parts.
- 2 queries with the sum: **143 -> 87 us (K40m), 114 -> 64 us (K40c)**; relative difference to the prompt kernel 8e-7. `KG_QSA_DEC`: most queries x K/V heads, default 16, 0 = off.
- With it the lists pay earlier in decode: against the dense mask -0.9 / +0.3 / +2.1 / +2.4 % at depth 2.7k / 3.7k / 4.7k / 5.7k, so `KG_QSA_LISTS_DEC` 2.9 -> 1.9 (from 4096 cells on).
- Server after a prompt of 5k / 24k / 50k tokens (old, new, new, old): 74.0 -> **76.25** / 72.95 -> **74.0** / 72.35 -> **72.8 t/s**; short context the same.

### 0124: top-k with cheaper digit counts, sampling from 3072 columns on (`bench/tk/`, ab208, 2026-12-25)
- The radix selection added each of its 16 counters over the warp on its own: 80 shuffles per digit. Now the counters are packed in pairs and scattered while they are added (4 + 2 + 1), two full steps finish: 9 exchanges.
- The sampled selection was only used for rows that do not fit in shared memory (8192 columns and more). With the cheaper counts it wins from 3072 columns on.
- K40m, k 512, 2 rows: 2048 columns 38 -> 29 us, 3072 41 -> 31, 8192 **76 -> 37**, 24640 69 -> 59; 1024 rows x 8192: 5.0 -> 1.4 ms. Same columns on smooth, tied and constant rows; 534 of 534 op tests on both cards.
- Server after 24k / 50k: 74.0 -> **74.9** / 72.7 -> **73.1 t/s**, same texts.
- Slower and dropped: the counters packed while counting.

### Negative: indexer keys of a decode batch loaded a group ahead (`bench/ix/`, ab209, 2026-12-25)
- 24640 keys, 2 tokens: 56.7 us as it is, 53.6 one group ahead, 59.6 two groups. Reading the keys alone takes 30 us, so little is left. 16 instead of 32 keys per warp gives the same for free: 53.7 (K40m), 52.2 -> 47.6 (K40c); taken.

### 0125: expert tiles with 3 columns per thread, tiles grouped by shape, about +1 % on prompts (`bench/mm6/`, ab209-ab213, 2026-12-25)
- Tiles of 33-48 columns left 2 of 8 warps of `kepler_mmid_gemm` idle, tiles of 17-24 ran as 32. With 3 columns per thread, each group of 3 in 4 places of shared memory, no warp is idle: ms per 256 tiles, gate/up iq4_xs, K40m 8.34 -> 7.35 and 5.65 -> 5.15;
  K40c 7.12 -> 6.62 and 4.83 -> 4.52. Each shape needs its own loop, a branch per step cost the full tiles 3-4 %.
- **First A/B: nothing** (pp4096 451.0 / 454.0, pp8192 449.9 / 451.9 new / old, ab211). The bench had only tiles of one width. With a mix the gain is gone: neighbouring blocks run different loops and push each other out of the instruction cache.
- A counting sort of the tile list by shape (one small launch) brings it back, also a little for the old kernel. 1024 tokens, sigma 1.0, ms by expert, old -> grouped, new:

| | gate/up iq4_xs | gate/up q4_K | down q4_K | down q5_K |
|---|---|---|---|---|
| K40m | 6.52 -> **6.08** | 6.32 -> 5.99 | 7.01 -> 6.82 | 7.31 -> 7.00 |
| K40c | 5.73 -> **5.31** | 5.51 -> 5.25 | 5.77 -> 5.53 | 5.94 -> 5.65 |

- llama-bench +0.2..0.5 % (random tokens, close to the noise); **server, 16k prompt of source code: 434.5 -> 439.4 t/s**, 24k prompt 430 -> 436. KLD 0.000000, op test 1562 of 1562 on both cards, same texts.
- Also in this patch: 16 keys per warp in the decode indexer (ab209).
- **Lesson:** a bench of a kernel with several code paths needs the mix of the paths, not one after the other.

### 0126: draft head without attention and experts on prompt tokens, +0.4 % (ab213, 2026-12-25)
- The head has one block, so of a prompt token only its K/V and its indexer key are read later. The rest was computed and thrown away; now it is not in the graph (`KG_MTP_CROP`, from 5 tokens on, 0 = off).
- Server, 16k prompt, mean of two passes: 439.4 -> 441.3 t/s. Expected were +4..5 %; the attention was still computed, see 0127.
- The batch size matters more: with `--spec-draft-n-ubatch 256` **445.6 t/s**, +19..28 MiB per card (12080 of 12206 MiB). Together with 0125 +2.6 % against 0124. The production command line still has 128.
- Decode, turns and code edits the same (77.7-78.2, 0.62-1.05 s, 115 / 106 / 112 t/s), same texts.

### 0127: the draft head only stores K/V on prompt tokens (`bench/hd/lptime.cpp`, ab214-ab216, 2026-12-25)
- Profile of the head on a 16k prompt: 0126 had left the attention in the graph (`build_attn_mha` adds itself to it), 145 of 244 ms of the head's kernels on the K40m. Now a batch without output writes K, V and the indexer keys and nothing else.
- The head reads only the first 1024 and the last 4096 tokens of a prompt (`KG_MTP_WINDOW`), so its cost is fixed per prompt, not per token. Its calls, cards waited for before and after:

| 16k prompt | 0126 | 0127 |
|---|---|---|
| `--spec-draft-n-ubatch` 128 | 814 ms | **518 ms** |
| 256 | 688 ms | **468 ms** |
| 1024 | 606 ms | - |

- The rest of the "5.5 % for the head" measured earlier is the last layer of the target: with the head its experts run for every token, not only for rows with output.
- Server: 16k 441.9 -> 447.9 t/s (128); 5k prompt 384 (0122) -> 420 (0127, 256). Same texts after 5k and 24k.
- **Crash on the way:** the tables of the selection had no reader left but were still inputs of the graph. ggml-alloc checks the size of an input only at the ops that read it, so the pool mask, which grows with the prompt, ran over the token ids of the next batch (`GGML_ASSERT(i01 >= 0 && i01 < ne01)`). They now stay out of the graph.

### 0127, full production test passed (`bench/ab216.sh`, draft ubatch 256, 2026-12-25)
- pp4096 451.6 t/s, six prompts 78.1 t/s, 13 repeated prompts, **98k prompt 232 s = 423 t/s, then 70.8 t/s** (0122: 236 s, 68.6), needle found, 40 of 40 varied requests, turns 1.05 / 1.20 / 0.62 s.
- Edits of code 115.6 / 106.6 / 112.3 t/s, 30 of 30 images, at most 12088 of 12206 MiB, 73 C, no CUDA errors.

### 0128: the last block of the target only stores its caches where the draft head reads nothing, +2..3 % on long prompts (ab217, 2026-12-25)
- With the head every prompt token went through the attention and the experts of block 39, because the head reads the hidden rows. It reads them only for the first 1024 and the last 4096 tokens.
- The drafter now tells the target before each batch when no row of it will be read (`llama_set_embeddings_nextn_skip`); block 39 then writes K, V and the indexer keys and nothing else, and the server does not wait for the cards after the batch.
- Server, old and new: 5k prompt the same (all of it is read), 24k 440 -> **449**, 32k 445.0 -> **454.7**, 50k 436 -> **448 t/s**. Same texts, decode the same, same memory.
- Without the head (llama-bench) the last block is cut in every ubatch without output: pp8192 451.4 / 452.0 -> 452.2 / 455.9, within the noise.
- `KG_MTP_SKIP_ROWS=0`: off.

### 0128, full production test passed (`bench/ab218.sh`, `bench/ab219.sh`, 2026-12-25)
- Clean build: pp4096 458.0, six prompts 78.09 t/s, 13 repeated prompts, **98k prompt 223 s = 440 t/s** (0127: 232 s, 423), needle found, 71.1 t/s after it, 40 of 40 varied requests, turns 1.05 / 1.21 / 0.63 s, edits 114.9 / 107.2 / 112.7, images 30 of 30, no CUDA errors.
- New check `bench/cancel.py`: a 30k prompt aborted after 8 and 25 s, then sent again (continues from the cache) and once without cache: same text. The aborts must come before the first full run, otherwise the server restores the prompt from its RAM cache and nothing is aborted.

### 0129: hyper-connections of a prompt split over the cards by tokens, +3 % (`bench/ab220.sh`-`ab223.sh`, `bench/gemm512.cpp`, 2026-12-25)
- With the tensor split both cards hold the same residual streams, so hc_post, RMS norm, hc_down, hc_up and hc_pre of a batch were computed twice. From 256 tokens on each card keeps the streams of its half of the tokens (blocks 2-38; block 1 has the PLE, the rows of the last one are read by the outputs).
- Done in the graph and the meta backend, the kernels do not know about it: a marked view makes the half without a copy, a marked `DSV4_HC_PRE` writes its half into the whole block input, then the cards exchange halves (int16 blocks as in 0092). Before hc_post each card only receives its half of the sum, so the bytes on the bus stay the same.
- **pp256 320 -> 334, pp512 413 -> 429, pp4096 463 -> 478, pp8192 457 -> 472 t/s**; decode unchanged. KLD against 0128 0.0044, the noise floor.
- Less than the +7..8 % of the idea, because:
  - cuBLAS does 256 x 8192 times 512 tokens in 1.07-1.14 ms, 1024 tokens take 1.50-1.57. Other operand forms (TT, NT, transposed product, pointer batch) end at 1.0-1.1.
  - 78 more exchanges per batch, and packing for them.
- First version +0..1.6 %: the receiving stream waited for the card's own work although it writes to a scratch buffer.
- The fused MoE tail computes the shared-expert gate 8 times per token. For decode this saves launches, for 1024 tokens it cost 38 ms instead of 21.5; above 32 tokens it is two kernels again.
- hc_pre without 64-bit divisions (as 0101 did for hc_post): no gain, the kernel waits for memory. Dropped.
- **Full production test passed** (`ab223.sh`): pp4096 476.1, 77.75 t/s, **98k prompt 217 s = 453 t/s**, needle found, 73.6 t/s after it, aborted prompts fine, 40 of 40, turns 1.12 / 1.26 / 0.64 s, edits 114.4 / 106.5 / 111.8, images 30 of 30, 12113 of 12206 MiB, 74 C.
- `KG_HC_SPLIT` (smallest batch, default 256, 0 = off), `KG_HC_SPLIT_WIRE=0` (halves in FP32), `KG_HC_SPLIT_RS=0` (whole sums).

### Closed on paper: AllReduce of the routed experts while the shared expert is computed (2026-12-25)
- The shared expert is split over the cards too. Today both partial results are added first and go over the bus once. An early AllReduce of the experts needs a second one for the shared expert after it: twice the bytes, and the last transfer starts at the same moment as today.

### A23 confirmed: the sketch of the target lm_head ran with 16 candidates, not 64 (0130, `bench/ab225.sh`, 2026-12-25)
- The default in the code was 16, 0072 documents 64. Production and all server tests since 0072 ran with 16. The joint KLD of 0104 (0.0468) was measured with it, too.
- Joint KLD of the production set of 0129 (K/V q8_0, all kernels) against the exact one, decode path, `mix2k`, 6 x 2048:

| sketch | KLD | median | perplexity | same top-1 | TV after top-k 40 |
|---|---|---|---|---|---|
| 16 (the old default) | 0.0466 | 0.0021 | +6.0 % | 97.5 % | 0.0239 |
| **64 (default from 0130)** | **0.0233** | 0.0014 | +3.1 % | 97.6 % | 0.0224 |
| off | 0.0054 | 0.0007 | +0.2 +- 0.16 % | 97.6 % | 0.0218 |

- So the kernels since 0104 cost nothing (0.0056 then, 0.0054 now, A24), and what the sketch still adds is in the tail that top-k 40 cuts off.
- Prompt path with 16k contexts (KLD / perplexity): code 0.0021 / +0.03 %, English 0.0096 / -0.1 %, Russian 0.0077 / +0.05 %. As in ab147.

### 0130: fixes, and larger n_kv steps at depth (2026-12-25)
- 64 candidates by default (above).
- A25: the drafter waits for the target before it decodes deferred draft rows after a batch without extracted rows (0128). Found by reading, the hang never happened here.
- Decode pads n_kv to 4096 cells from 4096 used cells on: 4500 tokens at 20k, step 1024 / 4096 in turn 77.88 / **78.23** / 78.06 / **78.50** t/s, same text (+0.5 %).
- **What 64 candidates cost** (`ab226.sh`, server, runs 16 64 128 64 16 128, same texts with all three): 77.89 / 78.16 with 16, **77.45 / 77.32 with 64 (-0.8 %, +0.2 ms per round)**, 76.41 / 76.28 with 128 (-2.1 %).
- **Full production test passed** (`ab226.sh`, clean build): pp4096 471.6, 77.24 t/s, 13 repeated prompts, 98k prompt 217 s = 452 t/s, needle found, 73.2 t/s after it, aborted prompts fine (2 of 3 aborted, texts equal), 40 of 40, turns 1.11 / 1.26 / 0.64 s, edits 114.7 / 106.5 / 112.3, images 30 of 30, 12114 of 12206 MiB, 72 C, no errors in the log.

### 0131: short chat turns, 0.63 -> 0.28 s for 15 new tokens (A28, `bench/ab227.sh`-`ab231.sh`, 2026-12-25)
- Timeline of a turn (`turntrace.cpp`, `LD_PRELOAD`; `turnfix.py`), 15 new tokens on 3.1k cached ones, 0130, ms: **checkpoints 3 x 80**, a batch of 1 token 72, a batch of 10 tokens 220, the last 4 tokens 65, draft head ~10. The first decode round of a request costs ~27 ms more (graph build and capture).
- **Checkpoints:** 70 MiB of GDN states were read tensor by tensor and card by card into pageable memory, 0.9 GB/s. Now both cards at the same time, each through two pinned halves of 2 MiB: **80 -> 22 ms**, the restore uses the same path. Greedy texts after restored checkpoints are equal with both ways (`ckpt.py`, `KG_STATE_STAGED=0`).
- **The token between the last answer and the last user message** had a batch and a checkpoint of its own. Up to 8 such tokens (`KG_CKPT_JOIN`) now go into the batch of the message, and the checkpoint is taken in front of them.
- **Batches of 9-40 tokens:** above 8 tokens the dense weights went to SGEMM, which first unpacks all of them, ~100 ms per batch. The column GEMV now runs up to 40 tokens (`KG_Q8R_COLS`), `llama-bench`, ms per batch:

| tokens | 9 | 10 | 12 | 16 | 20 | 24 | 32 | 40 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|---|---|
| limit 8 (before) | 160 | 163 | 167 | 175 | 185 | 195 | 212 | 256 | 281 | 335 |
| limit 64 | 82 | 87 | 93 | 115 | 137 | 160 | 202 | 248 | 305 | 428 |

- Server, prompt time of a turn, 0130 -> 0131:

| new tokens | 15 | 34 | 78 | 172 | 253 | 436 |
|---|---|---|---|---|---|---|
| 0130, s | 0.63 | 0.67 | 0.89 | 1.09 | 1.30 | 1.59 |
| 0131, s | **0.28** | 0.39-0.47 | 0.62 | 0.81 | 1.02 | 1.31 |

- **Found on the way:** two turns of the same length captured the second one as CUDA graphs, +80 MiB per card (12137 MiB in the full test, 69 below the limit). Batches of more than 4 tokens are no longer captured (`KG_GRAPH_MAX_TOKENS`): 12092 MiB.
- **A trap:** pinning the host buffer per card (upstream `ggml_cuda_copy_tensor_n`) crashes when two cards copy into the same buffer at once: one unpins pages that the other still uses. That path now runs with one device only.
- What is left at 65-256 tokens (420 ms at 65, 700 at 256): every weight of the model is read once per batch, whatever its size.
- **Full production test passed** (`ab231.sh`): pp4096 466 +- 9, 77.27 t/s, 13 repeated prompts, 98k prompt 216 s = 455 t/s, needle found, 68.8 t/s after it (another text than before: 73.2), restored checkpoints and aborted prompts fine, 40 of 40, turns 0.69 / 1.04 / 0.31 s (0130: 1.11 / 1.26 / 0.64), edits 114.7 / 106.9 / 112.0, images 30 of 30, 12092 of 12206 MiB, 75 C, no errors in the log.

### A27: what a second draft token costs (`bench/ab233.sh`, state 0131, 2026-12-25)
- Target alone, captured graphs, 200 runs: 1 / 2 / 3 / 4 tokens **18.86 / 22.04 / 26.44 / 31.20 ms**. The third token costs 4.4 ms, 3.8 of them in kernels.
- Where they go (K40m): experts +1.8 ms (24 + 16 layers of gate / up / down, linear in the tokens), dense weights and hyper-connections +1.4, router +0.2, attention +0.2, the rest small. Every kernel of the 3-token round is the variant for 3 columns, none falls back to a slow path.
- A round with 2 drafts is then ~22.7 + 4.4 + ~2 for the second draft pass = **~29 ms, as measured before (29.4-30.4)**. The break-even of 28 ms cannot be reached by removing a slow path; it would take cheaper experts.
- So a second draft pays only with a better head (calculated, 29.1 against 22.7 ms per round): with acceptances of 0.76 and 0.68 it is a tie (78.3 against 77.5 t/s), with 0.80 and 0.75 it gives +4 % over one draft with the same head. **A head trained for the first token only (`K_train` = 1) is the better goal:** 0.76 -> 0.80 is +2.3 % with one draft and needs no second token.
- (2026-12-26: training for the first token is closed; the same prices are the reason to measure v3 and A1 with two drafts again, PLAN A34.)

### 0132: exact lm_head for requests that need the whole row (A26, `bench/ab234.sh`, 2026-12-25)
- The sketch keeps the largest logits exact and estimates the rest. `top_k` <= 0, logprobs, mirostat and other samplers that look past the largest logits got the estimates. `llama-server` now asks for exact rows for such requests and only for them (`llama_set_exact_logits`).
- `bench/exact.py` (200 and 5000 logprobs per token, `top_k` 0 at temperature 1 and 1.5): texts and all reported probabilities are **equal to a run with `KG_TARGET_SKETCH=0`**. Normal requests before and after: same texts and speed. An exact round takes 1.1 ms more (22.8 -> 23.9 ms).
- **A latent crash found on the way:** the meta backend drops its cache of split states at the first tensor that differs from the last graph. Here that was the last node (another name), and the recursion through ~2000 tensors overflowed the stack. The states are now filled in from the sources up. `bench/segv.cpp` (`LD_PRELOAD`) prints the stack of such a crash.
- **Full production test: PASS** (new script `bench/fulltest.sh`, 17 checks with limits): pp4096 472.9, 77.3 t/s, a turn of 15 new tokens 284 ms, 98k prompt 454 t/s, 71.2 t/s after it, slowest edit 106.7 t/s, 40 of 40 varied requests, 30 of 30 images, 12094 of 12206 MiB, 76 C.

### A29: task benchmark, production against exact settings (`bench/tasks.py`, ab236-ab238, state 0132, 2026-12-25)
- 296 generated tasks with computed answers: greedy, thinking on, at most 6000 tokens. **production** = the server settings (sketch, int16 wire, K/V q8_0, all own attention kernels); **exact** = none of these, K/V f16 (q8_0 at 98k, f16 does not fit there).
  Both use the same GGUF, so this measures our shortcuts, not the quantisation of the model.

| part | production | exact | tasks |
|---|---|---|---|
| code (run against tests) | 11 | 12 | 16 |
| reasoning | 27 | 28 | 30 |
| Russian | 17 | 18 | 18 |
| tool calls | 16 | 16 | 16 |
| 12 questions on each of two documents, 32k | 24 | 24 | 24 |
| 12 questions on one document, 98k | 11 | 12 | 12 |
| second set: 180 new seeds of the short kinds | 169 | 169 | 180 |
| **all** | **275** | **279** | **296** |

- Solved by one side only: 9 production, 13 exact, exact McNemar p = 0.52. The first 116 tasks gave 3 against 7 (p = 0.34), so the second set was run as an independent check: 6 against 6.
  **No measurable loss.** The limit of the test: difference -1.4 % with a 95 % interval of about -4.5..+1.8 %, a smaller loss would not show.
- Length works: 35 of 36 questions that need several passages are right at 32k and 98k with production settings. The miss: one of 14 warehouses overlooked in a sum over the whole 98k document.
- Weak spots of the model itself, both settings: letter-by-letter string edits (8 of 21 and 8 of 17 wrong answers), and long thinking that runs into the limit (`lcs`, `wild`).
- The texts are almost never the same between the settings (16 of 296): one different rounding is enough, so equal scores and not equal texts are the thing to compare.
- Grader fault found and fixed: the first code score (7 of 16) failed answers whose own self-checks under `__main__` were wrong. The solution is now imported as a module.
- Baselines: `bench/tasks-0132-production.json`, `bench/tasks-0132-exact.json`; compare a later state with `tasks.py cmp`.

### Closed: suffix tree over earlier answers (TOTEST Phase 1: `bench/xtree.py`, ab239, 2026-12-25)
- Idea: keep the outputs of past requests in one global suffix tree and draft from it, next to the automaton of the current request (0068, 0117).
- Simulated on 30 real answers (103k tokens): five topics, six separate chats each about the same kind of project, the case that should suit it best. Prices from the 0117 round log.
- Tokens from suffix rounds 3.8 -> 4.5 % at the minimum match of today (12), speed 78.30 -> 78.39 t/s: **+0.1 %**. Best topic (Ktor) +0.6 %, Python and Russian chat 0. Larger minimum matches: less.
- Drafts from earlier answers are right less often than those from the own request (72 against 81 %). Code that repeats across chats is short and close to what the head predicts anyway. Not built.

### 0133-0136: single upstream commits, disk prompt cache (A31: `bench/diskcache.py`, ab240, 2026-12-25)
- 0133 (upstream #32159, one-column `MUL_MAT_ID` store past the expert rows) and 0134 (#34531, out-of-range `id_slot`): small fixes, applied as they are. No speed change.
- **0135 (upstream #32303, `--cache-disk`) + 0136 (ours): switching between long chats without reading the prompt again, also after a restart.** One slot, `--cache-ram 512 --cache-disk DIR --cache-disk-max-size 20480`, chat A 86k tokens, chat B 28k:

| step | time to the first token | tokens read |
|---|---|---|
| A, first question | 183.5 s | 86038 |
| B, first question | 61.5 s | 28530 |
| **back to A** | **2.7 s** | 122 |
| back to B | 3.3 s | 107 |
| **server restarted, A again** | **5.1 s** | 127 |
| B again | 4.3 s | 107 |

  All 7 answers right. Speed after a restore as before; at most 11996 MiB; server RSS 2.3 GiB.
- 0136 was needed for our series: the compact indexer cache (0082) would have written its token count into the compatibility id (harmless only while the context is empty); the draft context has rows that wait for the head (0117), flushed now before the save at shutdown; and upstream skips a state above the `--cache-ram` limit altogether, now it only passes through the RAM, so a small limit is enough.
- **Cost:** 1.3 GiB on the disk for 86k tokens (state 1.0 GiB, the rest checkpoints), 0.7 for 28k, written at every switch and at shutdown (1.5-2 s per switch, 4 s at shutdown). A longer version of a chat does not replace the older file, because the thinking of the last answer is dropped from the history and the older prompt is then no prefix. So `--cache-disk-max-size` is needed.
  The files hold the chats in plain text, unencrypted.
- Three checks of `test-server-component` fail on the rig, all in one case of the new test: its 1 KB files are written within the same 4 ms tick of the kernel clock (`CONFIG_HZ=250`), so "the oldest file" is undefined. Real files take over 100 ms.
- Not taken: `--kv-offload-dir` (#34174), only with the 256k work; Hadamard-folded weights, only with A12.
- **Full test passed** (`fulltest.sh`): 473.6 t/s at 4096, 77.06 t/s, 98k prompt 453 t/s with the needle found, 71.1 t/s after it, turn of 15 tokens 285 ms, edits from 106.7, 40 of 40 varied requests, images 30 of 30, 12094 MiB, 76 C.

### Closed: skipping attention cells with a negligible weight (`bench/ab224.sh`, `bench/qcnt.diff`, 2026-12-26)
- Idea (Skip-Softmax, BLASST): no V work for cells whose weight is below 1e-6 of the maximum. The kernels work on groups of 4 cells for 4 heads at once, so a whole group must be negligible in all 4 heads.
- Counted on real text, a 24k prompt and 600 tokens after it (795 M cells). Share below 1e-6 / 1e-5 / 1e-4 / 1e-3 of the running maximum:

| | 1e-6 | 1e-5 | 1e-4 | 1e-3 |
|---|---|---|---|---|
| prompt, single cells | 0.1 % | 0.5 | 3.1 | 14.2 |
| prompt, groups of 4 | **0.0 %** | 0.0 | 0.2 | 2.0 |
| decode, single cells | 0.0 % | 0.1 | 0.4-0.7 | 2.9-3.9 |
| decode, groups of 4 | **0.0 %** | 0.0 | 0.0 | 0.0-0.2 |

- The sparse attention has already thrown away the unimportant cells: what the indexer selects matters. Nothing to skip, even at 1e-3, which would change the results. The estimate of +3.1-4.4 % on prompts is refuted; not built.

### K/V in host RAM, step 2a: how old the selected cells are (`bench/qage.diff`, ab241, 2026-12-26)
- Means over the 10 attention layers of the target, calls at more than 80k tokens. "code": 96k of source, then 1500 tokens. "document": 12 questions on 86k tokens. Cells per layer and call (both queries of a round together):

| | cells | older than 16k | 32k | 48k | 64k | 72k |
|---|---|---|---|---|---|---|
| decode, code | 3569 | 1422 | 755 | 440 | 213 | 185 |
| decode, document | 2822 | 1914 | 1625 | 1302 | 924 | 697 |
| 1024 prompt tokens, code | 42698 | 28276 | 21498 | 11711 | 8225 | 6512 |
| 1024 prompt tokens, document | 80661 | 64598 | 49277 | 34382 | 18930 | 11055 |

- **A window of the newest cells is not enough:** on a document a third of the selected cells is older than 64k at a depth of only 87k, the attention looks everywhere. Code stays close (6 %).
- **But the old cells repeat from round to round.** Document, decode, cells older than 64k: 924 per call; not used in the call before 394, in the last 8 calls 158, in the last 64 calls **45**.
  So the VRAM should hold the newest cells plus a cache of recently used old ones. 64 calls are ~40 MiB per card (calculated).
- Cost of a round (calculated from `pinkv.cu`, 5.6 GB/s per card), at 256k with ~80 % of the cells outside the window: without the cache ~2.2 ms, **with it ~0.2-0.4 ms** instead of the 1.0-3.8 ms estimated before.
- Prompts: a batch of 1024 tokens on a document reads practically every cell. At 256k that is ~1 GB per card and batch from the RAM, ~185 ms on ~2250 (+8 % at the end, about half of that on average), through a buffer of ~100 MiB per card for one layer.
  Reading the cells of every query on its own instead of once per batch would be ~10 times as much, so prompts need this buffer.

### Closed on the evidence so far: a draft head trained for the first token (2026-12-26, numbers of the Colab pilot of 2026-12-23, reported by the second session)
- Held-out test of the pilot: 448 answers, 338,207 positions, teacher-forced, PyTorch port. First-token top-1, %, and paired difference to the stock head in points (standard error 0.07-0.15):

| group | stock | v3 | A1: 52M dense weights | A2: + 805M expert weights |
|---|---|---|---|---|
| code, no thinking / thinking | 92.7 / 87.5 | -0.37 / -0.36 | +0.03 / -0.06 | -0.06 / -0.01 |
| English | 78.8 / 76.2 | -0.10 / -0.28 | -0.02 / -0.15 | -0.09 / -0.24 |
| Russian | 81.0 / 74.6 | -0.73 / -0.64 | -0.36 / -0.31 | -0.34 / -0.35 |

- First-token cross-entropy: stock 0.7813, A1 0.7804, A2 0.7803. The training was flat from about step 560 of 1014, and 15 times the weights changed nothing. The stock head is at its limit with this input.
- **Not tested:** the first token alone (A1 and A2 trained two steps with weights 1 / 0.7 and started from v3), and features of more layers. So this is no proof, but the 0.78-0.82 of TOTEST has no support: it came from a report, not from a measurement.
- What it could pay: +0.5 points, more than any head reached, is **+0.3 % t/s** (0.005 of 1.76 tokens per round). The +2.3 % need +4 points. Not worth the Colab units; the dumps are gone and would have to be made again.
- Would reopen it: the entropy of the target's top 20 on the same positions well below 0.78, or a published gain on the first token of a native MTP head from extra layers.

### Profile of 0136 (`bench/ab242.sh`, 2026-12-26)
- Wall time, captured graphs, target alone: 18.93 ms for 1 token, 22.16 for 2.
- **A round with one draft**, kernel time in ms (it contains the waiting for the other card, so the columns are no sum of work):

| part | K40m | K40c |
|---|---|---|
| hyper-connection sites with exchange, norm, router | 6.93 (78 launches) | 6.16, as separate kernels |
| experts: gate + up / down | 3.09 / 1.90 | 4.66 together |
| q8 groups on one input | 2.72 | 2.55 |
| other dense q8 | 2.66 | 2.48 |
| delta net / its convolution state | 1.56 / 0.36 | 1.22 / 0.36 |
| lm_head sketch + rescoring | 0.81 | 0.80 |
| attention kernel, short context | 0.60 | 0.39 |
| draft head | 1.65 | 1.29 |
| target, sum / launches | 23.44 / 639 | 21.51 / 926 |

- 2 tokens at depth 81920, graphs off: kernel sum 26.79 / 24.34 ms.
- **Prompt, ms per 1024 tokens at depth 4k-8k** (wall ~2165), K40m / K40c: experts 628 / 538, cuBLAS ~732 / ~696, sparse attention 226 / 155, delta net 52 / 53, q8 to float 36 / 37, exchange ~31, all other kernels below 20 each.
- cuBLAS by shape, GFLOP/s: 6144 x 1024 x 2048 3323-3963, 4096 x 1024 x 2048 3314-3920, 2048 x 1024 x 2048 2747-3422, 256 x 512 x 8192 1868-2161, 256 x 1024 x 2048 1500-2640.
- What follows: the hyper-connection sites are now the largest part, ahead of the experts.
- **The break-even of a second draft moved** (calculated): ~29.1 against 22.7 ms per round, so it pays when both drafts are accepted in more than ~50 % of the rounds. It was ~67 % when the heads v3 and A1 were rejected (0105: 24.2 against 32.5 ms), so these two have to be measured again (PLAN A34). The stock head stays out: ~35 %, from 68.9 t/s at 30.4 ms (0112).

### Two drafts per round pay now with a retrained head (A34, `bench/ab243.sh`, state 0136, 2026-12-26)
- t/s, 24 prompts x 512 tokens, greedy. `KG_MTP_ADAPT` = limit of (probability of the first draft) x (recent acceptance) for the second draft, 0 = always two:

| head, drafts | code | English | Russian | code, thinking | English, th. | Russian, th. |
|---|---|---|---|---|---|---|
| stock, 1 (first / last run) | 88.4 / 88.0 | 79.4 / 79.2 | 77.8 / 77.4 | 83.1 | 78.7 | 77.3 |
| A1, 1 | 88.1 | 78.9 | 78.4 | | | |
| A1, 2 always | 95.5 | 74.2 | 75.8 | | | |
| A1, 2, limit 0.75 | 94.4 | 77.9 | 77.6 | | | |
| A1, 2, limit 0.85 | 94.2 | 78.7 | 78.5 | 85.2 | 77.5 | 77.8 |
| v3, 1 | 87.6 | 78.9 | 77.6 | | | |
| v3, 2 always | 95.4 | 75.0 | 73.2 | | | |
| v3, 2, limit 0.75 | 94.2 | 79.4 | 78.1 | | | |
| v3, 2, limit 0.85 | 93.8 | 78.7 | 77.9 | 84.2 | 77.9 | 78.1 |

- **Code +6-7 %, prose a tie within 1 %**, with thinking +1-2 % on code. One draft: 22.2 ms per round, two: 28.8. In December (0105) the same head gave +2-5 % on code and cost 1-9 % elsewhere, because a round with two drafts was 8.3 ms longer; now it is 6.6.
- One draft with these heads is as fast as the stock head: no loss from the swap.

### 0137: lower limits and hysteresis for the second draft (A34, `bench/draftsim.py`, `bench/ab245.sh`, `bench/ab248.sh`, 2026-12-26)
- 40 prompts x 700 tokens in 10 groups (`bench/draftlog.py`), rounds logged with always two drafts and replayed. The optimum is flat: limits 0.60-0.75 differ by 0.3 %. Taken: 0.70, and 0.60 while the last round already had two.
- Measured, t/s (another build, q8_0 K/V; the head A1 against the stock head):

| kind of text | stock, 1 draft | stock, up to 2 | v3, up to 2 | **A1, up to 2** |
|---|---|---|---|---|
| code | 83.7 | 82.8 | 91.0 | **91.4 (+9 %)** |
| JSON, YAML | 83.6 | 83.9 | 90.1 | **89.5 (+7 %)** |
| maths | 83.9 | 85.1 | 90.5 | **89.9 (+7 %)** |
| text with code and tables | 80.6 | 78.2 | 84.2 | **85.1 (+6 %)** |
| prose, 3 languages | 75.0 | 72.0 | 73.5 | **74.7 (-0.4 %)** |
| code, thinking | 81.7 | 81.2 | 84.7 | **85.4 (+4 %)** |
| JSON, thinking | 82.6 | 81.1 | 84.9 | **88.4 (+7 %)** |
| maths, thinking | 82.3 | 82.9 | 85.2 | **85.4 (+4 %)** |
| mixed, thinking | 80.3 | 77.9 | 81.5 | **81.4 (+1 %)** |
| prose, thinking | 72.8 | 72.6 | 72.5 | **74.5 (+2 %)** |

- **With A1 no kind of text loses more than noise, the mean of the groups is +5 %.** The stock head gains nothing from a second draft. The simulation had promised +2 % more: the rounds are 0.5-1 ms longer than calculated.
- Dropping a weak second token before the verification (joint probability < 0.40): +0.5 % in the simulation, -0.7 % measured (within the noise): left out.

### A change between one and two drafts costs 1-2 ms: too few captured graphs are kept (`bench/ab252.sh`, `bench/roundtime.py`, 2026-12-26)
- Time of a round by the rounds before it, ms (median / mean; 40 prompts x 700, head A1, rule of 0137). `KG_GRAPH_MAX_INST` = captured graphs kept per card (0076):

| round | limit 120 (default) | limit 400 |
|---|---|---|
| 1 draft after 1 draft | 22.9 / 23.2 | 22.8 / 23.0 |
| 1 draft after 2 drafts, both right | 24.0 / 25.2 | 23.2 / 24.2 |
| 2 drafts after 1 draft | 30.1 / 30.7 | 29.3 / 30.2 |
| 2 drafts after 2 drafts | 29.7 / 29.9 | 29.5 / 29.7 |

- With both lengths in use, 120 are not enough: graphs of one length are dropped and captured again. With 400 the ten kinds of text gain 1.7 % on average (from -0.7 to +4.7 %; between two runs up to ~1 % is noise).
- The draft and the host are not the reason (0.1 ms, and the same draft time in all rows). A second draft costs 6.7 ms when the length does not change.
- Each graph takes ~1 MiB, and at 100k only ~110 MiB are free: `bench/ab255.sh` measures how many are needed once the pool mask is gone.

### 0143 + 0144: 400k tokens, full test passed with up to two drafts (`bench/ab266.sh`, `ab267.sh`, `ab268.sh`, 2026-12-27): PASS
- `BIG=2 NMAX=2 bench/fulltest.sh`: `-c 409600 -ub 1024 --cache-ram 0 --ctx-checkpoints 4`, `KG_KV_HOST=1 KG_KV_SLOT_MIB=300`, head A1. The model is trained for 1M tokens.

| full test, head A1 | 0141, two drafts, 100k | 0142, one draft, 256k | **0144, two drafts, 400k** |
|---|---|---|---|
| six standard prompts, t/s | 77.2 | 76.5 | 79.0 |
| pp4096, t/s | 469 | 463 | 476 |
| long prompt, t/s | 98k: 456 | 240k: 411 | **380k: 379** (17 min) |
| decode after it, t/s | 72.4 | 68.0 | 61.8 |
| turn of 15 new tokens, ms | 289 | 297 | 298 |
| most VRAM, MiB / hottest card | 12065 / 76 C | 12058 / 76 C | 11976 / 76 C |

- All 17 checks passed, 0 errors.
- **Questions at 385k tokens (`tasks.py long400`, one draft): 11 of 12 right**, answers at 62-70 t/s. The wrong one sums all 14 warehouses: every one was found, one number was read as 73 instead of 13. The same kind of mistake as at 240k (42 instead of 60). There is no reference run without K/V in host RAM at this depth, so model or rounding is open; one document only.
- Host RAM: 8.4 of 16 GB available with the server running. 4.2 GiB are pinned (calculated).
- **0143, `KG_MTP_CTX` (default 32768): the draft cache no longer grows with the context.** The head only gets the first 1024 and the last 4096 tokens of a prompt. At 100k, ten kinds of text and 14000 tokens in one answer:

| draft cache | mean, t/s | 14000 tokens, t/s | most VRAM, MiB |
|---|---|---|---|
| 102400, as before | 84.9 | 70.5 | 12040 |
| 32768 | 85.3 | 70.7 | 11983 |
| 16384 | 85.2 | 70.6 | 11973 |

- A full one is cut back to its first 1024 tokens. One answer of 20000 tokens with 16384 cells: 71.5 t/s in the 1000 tokens before the cut, 68.6 with it, 69.7 after it; with the large cache 71.5 / 68.9 / 69.7 at the same places. Free of cost. The text differs from there on: another number of drafts per round means other kernels and other rounding.
- 0144: the one-block top-k takes up to 131072 columns (400k tokens are 102400 pools). With a sample of 2048 of them 3 % of the rows would keep too many columns and take the slow path, with 4096 it is 0.005 % (`bench/topksim.py`, simulated).
- The tested build had `KG_MTP_CTX` off by default and set by the scripts; the patch only changes that default.

### A5: three neighbouring tokens use 16 different experts, not 24 (`bench/exunion.diff`, `bench/ab265.sh`, 2026-12-27)
- Different experts per layer for g neighbouring tokens, 8 picks each, mean over 40 layers and one batch of 512 tokens (the runs then stopped with out of memory: layer split, small sample):

| text | 2 tokens (16 picks) | 3 tokens (24) | 4 tokens (32) |
|---|---|---|---|
| code | 12.3 | 15.7 | 18.8 |
| docs | 12.5 | 16.1 | 19.3 |

- So 23 % of the expert reads are repeats in a round of 2 tokens and **33-34 % in a round of 3**. The kernel for 2 tokens saved ~20 % of the weight decodes and still lost 3 % (registers, x read twice), and 3 tokens need even more registers per row. Parked: only worth a bench if x can stay in shared memory at no cost.
- `llama-imatrix` does not run with `-sm tensor` (it cannot read a split tensor), hence the layer split.

### Negative: a third draft token; the limits for the second one are flat (`bench/ab264.sh`, 2026-12-26)
- 0141, head A1, `bench/draftlog.py` (ten kinds of text), limit up / down for a further draft token:

| most drafts, limits | mean, t/s | code | prose | ms per round, code |
|---|---|---|---|---|
| **2, 0.70 / 0.60** (default), two runs | 84.7, 85.1 | 91.7, 91.8 | 74.6, 75.3 | 30.1 |
| 2, 0.60 / 0.50 | 85.1 | 91.8 | 74.9 | 30.2 |
| 2, 0.75 / 0.65 | 84.8 | 91.8 | 75.1 | 30.0 |
| 3, 0.70 / 0.60 | 80.7 | 86.1 | 72.6 | 38.4 |
| 3, 0.80 / 0.70 | 81.3 | 86.5 | 73.6 | 37.0 |

- **The third token loses 4-5 % and is worse on every kind of text.** On code it brings 0.55 tokens per round (2.76 -> 3.31) for 8.3 ms more, but a round with two drafts makes a token in 10.9 ms, so 8.3 ms would have to bring 0.76.
- The limits stay: the three pairs differ by less than two equal runs.

### Negative: Strassen-Winograd on the prompt SGEMMs (A35, `bench/ab249.sh`, 2026-12-26)
- cuBLAS 11.8, one level, only the time of the parts (no result computed), whole product against seven of quarter size:

| rows x tokens x K | K40m whole / 7 parts, ms | K40c whole / 7 parts, ms |
|---|---|---|
| 6144 x 1024 x 2048 | 7.44 / 7.89 (+6 %) | 6.81 / 7.54 (+11 %) |
| 4096 x 1024 x 2048 | 5.18 / 6.63 (+28 %) | 4.72 / 6.15 (+30 %) |
| 2048 x 1024 x 2048 | 2.62 / 3.76 (+43 %) | 2.65 / 3.15 (+19 %) |

- The smaller products run at a lower rate than the 12.5 % that Strassen saves, before a single addition (another 0.5-1.3 ms). Closed.

### Deployed: 0141 with the head A1 and up to two drafts (2026-12-26)
- The service after the switch: 77.4 t/s on the six standard prompts, 3 of 3 equal texts on three prompts, 13 repeated prompts answered (0109 could abort there), images answered, no error, no restart, 11998 MiB per card. All libraries come from the frozen copy.

### 0142: contexts of 256k, full test passed (`KG_KV_HOST=1`, `BIG=1 bench/fulltest.sh`, `bench/ab263.sh`, 2026-12-26): PASS
- K/V of the attention layers in host RAM, a table of the used cells in VRAM. Against the version of `ab257`: no copy ahead, points of two outside reviews (order of writes and resets, layer known from the address, minimum size of the table).

| full test, head A1 | 0141, two drafts, 100k | 0141, one draft, 100k | 0142, one draft, 256k |
|---|---|---|---|
| six standard prompts, t/s | 77.2 | 77.1 | 76.5 |
| pp4096, t/s | 469 | 475 | 463 |
| long prompt, t/s | 98k: 456 | 98k: 454 | **240k: 411** |
| decode after it, t/s | 72.4 | 70.1 | 68.0 |
| turn of 15 new tokens, ms | 289 | 285 | 297 |
| most VRAM, MiB / hottest card | 12065 / 76 C | 12044 / 76 C | 12058 / 76 C |

- All 17 checks passed in each of the three, 0 errors in the server logs.
- **Questions at 240k tokens: 35 of 36 right** (three documents, `bench/tasks.py`). The wrong one is the one of `ab257`, word for word the same answer; with `-ub 512` it was right. So a near tie that the rounding decides, and no sign of damaged K/V: the other 35 read the same tables.
- Settings: `-c 261888 -ub 1024 --cache-ram 0 --ctx-checkpoints 4`, `KG_KV_SLOT_MIB=300`; two drafts are not tested at this size.

### Neutral: router inside the site kernel for 3 tokens (`bench/router3.diff`, `bench/ab260.sh`, 2026-12-26)
- Repeat of `ab256` with a build check, 0140 + 0141, head A1, up to two drafts, two runs each: mean of ten kinds of text **85.4 t/s with two tokens only, 85.5 with three**; rounds of 3 tokens at most 0.1 ms shorter, estimated were 0.2. That is the noise between equal runs. Not integrated.
- All 12 texts of `bench/grouptest.py` are the same in the four runs. In `ab256` they differed between runs, so this also confirms 0140 with two drafts.

### 0141: fixes from an outside review of the repo (`bench/ab262.sh`, 2026-12-26)
- The rule for the second draft token starts every request in the same state; of two exactly equal logits the lower id wins (the device writes the largest ones in the order its blocks finish); an F16 mask of two pools is no longer read as a pool count (cannot happen with this model); `KG_QSA_INDEX=0` turns off the pool counts as well; a deferred AllReduce that no graph consumed runs before one that is not deferred.
- Speed: 84.8 t/s against 85.0, noise. Texts reproducible with one and two drafts.
- Not explained: with two drafts the very first request after the start drafts one token less than its repeats (207 / 208, same text, same number accepted). The reset of the rule did not change that.
- Checked and not a bug: `GGML_ASSERT(!counts || by_order ...)` cannot fail here, `by_order` is constant for this model and nobody passes a `sel_mask`.

### 0140: greedy texts are reproducible, the cards no longer switch kernels (`bench/ab258.sh`, `ab259.sh`, `ab261.sh`, 2026-12-26)
- Three prompts, ten times each on one running server, T = 0 (`bench/sametext.py`). Equal texts of ten, prompts 1 / 2 / 3:

| | before | 0140 |
|---|---|---|
| one draft | 10 / **6** / **7** | 10 / 10 / 10 |
| up to two drafts (rule of 0137) | 10 / 10 / 10 | 10 / 10 / 10 |
| captured graphs, card 0 / card 1, two drafts | 17808 / **33127** | 17515 / 17513 |
| mean of ten kinds of text, t/s | 84.9 | 85.1, 85.0 |

- So `ab256` was wrong to suspect the second draft: **one draft is affected too, and most likely 0109 in production** (it has the same code; not tested).
- **Not a race.** Two fresh servers gave the same pattern of draft counts over the ten repeats, and without graphs, without the site kernel or without the deferred AllReduce all repeats were equal.
- **Cause:** a round that is evaluated or captured (not replayed) launched the pending AllReduce of the *other* card at once, because this card may block the host while its reduction waits for the peer. The other card then ran the plain kernels instead of the fused one. Both are right, but they round differently, and a near tie in the text can flip. Which rounds are captured depends on the requests before.
- **Fix:** only the data and the flags of the peer's reduction are sent; it stays pending and is fused as always. The first try (`ab259`) changed nothing: a second flush at the end of every evaluated graph had the same effect.
- The other card no longer captures its graphs twice. That does not show in the speed.
- Left over: with up to two drafts the first request after the start drafts one or two tokens less than its repeats (texts equal), see 0141.

### 256k repaired: 180k and 240k prompts in a row, images, rollbacks, no crash (`bench/ab257.sh`, 2026-12-26)
- `-c 261888 -ub 1024`, one draft with the stock head, images loaded, K/V of the target in host RAM. The crash of `ab254` did not come back: 24 questions at 180k / 240k, 2 aborted requests, restored checkpoints with equal texts, 40 varied and 13 repeated prompts, 30 images. No error, at most 12102 of 12206 MiB, 72 C, ~9 GB of host RAM available.

| tokens in the prompt | right | prompt, t/s (`-ub 512` before) | answers, t/s |
|---|---|---|---|
| 179092 | 12 of 12 | 424 (345) | 66-75 |
| 241956 | **11 of 12** | 405 (334), 10 min | 68-74 |

- The wrong answer: one warehouse read as 42 crates instead of 60, 42 being the number of two others; the other questions got the 60 right. `-ub 512` had 12 of 12. One of 12 does not show whether it is chance or `-ub 1024`; more questions at this depth are needed.
- **Negative: copying the next layer ahead.** Prompt of 180000 tokens at 417 t/s with it, 427 without, decode equal (72.4 t/s), same text. It goes.
- Short chats 85.7 / 76.7 / 75.7 t/s (code / English / Russian): the loss of `ab254` is gone.
- All 12 texts of `bench/grouptest.py` equal those of `ab247`, with K/V in VRAM and in host RAM. They differ from the usual set at 100k because K/V in host RAM use the cell lists at any depth, and the list kernel rounds differently from the dense one below 4096 cells.

### Invalid as a router test, but a finding: texts with up to two drafts are not reproducible (`bench/ab256.sh`, 2026-12-26)
- The router for 3 tokens did not compile and all four runs used the same binary (0137, 400 graphs). Speed noise between equal runs: ~0.3 %.
- **The greedy texts of `bench/grouptest.py` differ between these equal runs** with up to two drafts. The rounds of `bench/draftlog.py` were identical in all four. `bench/ab258.sh` repeats three prompts ten times in nine variants to find the part that is not deterministic. Explained and fixed in 0140.

### 0139: 200 captured graphs per card instead of 120: +2.1 % with up to two drafts (`bench/ab255.sh`, 2026-12-26)
- 0138, head A1, `-c 102400`, 40 prompts x 700, mean of ten kinds of text:

| graphs kept | t/s | captures on the K40m | most VRAM, MiB |
|---|---|---|---|
| 120 | 82.9 | 72577 | 12007 |
| 160 | 84.4 | 16111 | 12039 |
| **200** | **84.7** | 11108 | 12058 |
| 400 | 85.0 | 6852 | 12185 |

- Prose 73.3 -> 74.2, maths 89.1 -> 91.2, JSON with thinking 85.5 -> 88.9. 400 would leave 20 MiB, so 200.

### 0138: no mask and no table for the indexer: +1.6 % in decode at 96k, 65 MiB free (`bench/ab253.sh`, 2026-12-26)
- With one sequence the pools a token sees are the first n, so n replaces the mask; and while every token lies in the cell of its rank, pool p has the cells 4p..4p+3, so the table of all pools is not filled and uploaded in every round (in two contexts, target and draft head).

| `-c 102400`, one draft, stock head | before (two runs) | number, no mask | + slices of 256 | + no table |
|---|---|---|---|---|
| code / English / Russian, t/s | 85.9 / 77.7 / 77.4 | 86.4 / 78.1 / 77.8 | 86.1 / 77.9 / 77.7 | 86.2 / 78.0 / 77.7 |
| 1500 tokens after 24k / 96k, t/s | 78.6 / 88.5 | 78.9 / 89.0 | 78.8 / 88.9 | **79.2 / 89.9** |
| prompt of 24k / 96k, t/s | 470 / 461 | 469 / 461 | 466 / 458 | 469 / 461 |
| VRAM at the end, MiB | 12077 / 12086 | 12008 / 12020 | 12008 / 12020 | 12019 / 12023 |

- All 14 texts are identical in all five runs. **The prompts gain nothing:** the estimate of 1 % for filling and uploading the mask was wrong.
- The slices free nothing at 100k (the peak is elsewhere); they are for 256k, where the scores of 1024 tokens take 256 MiB. Speed: a tie.

### 256k, step 1: the table of cells simulated on real lists (`bench/qdump.diff`, `bench/slotsim.cpp`, `bench/ab244.sh`, 2026-12-26)
- All selected cells of a 96k code prompt + 1500 tokens and of 12 questions on 86k of documents, replayed. Missing cells per layer and call in decode (of ~3570 / 2820 selected), at more than 80k tokens:

| slots per layer | direct, code / doc | 4-way, code / doc | newest cells + LRU part, code / doc |
|---|---|---|---|
| 24576 (like ~58k at 256k) | 523 / 557 | **301 / 293** | 337 / 335 |
| 32768 | 366 / 420 | 168 / 193 | 171 / 317 |
| 57344 | 87 / 181 | 35 / 55 | 54 / 68 |

- 4-way is the choice: half the misses of a direct-mapped table. At 544 bytes per cell and 5.6 GB/s 300 cells are ~0.3 ms per round over 10 layers (calculated), direct-mapped ~0.55.
- Prompts miss 50-70 % of the cells at this ratio: the whole layer goes over PCIe per batch, no table.

### Negative: the ready-made KeplerAs SGEMM kernels on our shapes (A36, `bench/kas/kasbench.cpp`, `bench/ab246.sh`, 2026-12-26)
- PPoPP'17 kernels against the best of the four cuBLAS forms, change of speed on K40m / K40c. The results are equal bit for bit.

| shape | cuBLAS, GFLOP/s | 192 x 192 tiles | 128 x 128 tiles |
|---|---|---|---|
| 6144 x 1024 x 2048 | 3415 / 3729 | -12.5 / -10.1 % | **+2.5** / -1.9 % |
| 4096 x 1024 x 2048 | 3282 / 3582 | -12.2 / -13.2 % | **+4.1** / -0.6 % |
| 2048 x 1024 x 2048 | 3254 / 3138 | -19.6 / -16.6 % | -2.9 / **+10.1** % |
| 256 x 1024 x 2048 | 1701 / 1688 | -4.9 / -0.8 % | +14.1 / +14.1 % |
| 3072 x 3072 x 3072 | 3388 / 3638 | -3.9 / +7.2 % | -2.5 / -3.8 % |

- Below the limit of +8 % on the K40m for the large shapes. Taking the better kernel per card and shape would save roughly 10-15 of 2165 ms per 1024 tokens (estimate) and needs x transposed as well. Closed.

### 256k, step 2b: K/V in host RAM costs 1 % in decode and 4-5 % on prompts, same texts (`patches/0142`, `bench/ab247.sh`, 2026-12-26)
- `KG_KV_HOST=1`: K/V of the 10 attention layers in pinned RAM, written there by the same kernels; VRAM holds a 4-way table of cells per layer (`KG_KV_SLOT_MIB`). Two small kernels per layer look up the cells and fetch the missing ones over PCIe,
  the attention kernel is unchanged. A cell only enters the table when it is used. Prompt batches copy the whole layer over the table first. All state lives in VRAM, so CUDA graphs replay it.
- At `-c 102400`, one draft, lists of cells also at shallow depth (`KG_QSA_LISTS_DEC=0`):

| | K/V in VRAM | table of 310 MiB | table of 122 MiB (~as at 256k) |
|---|---|---|---|
| code / English / Russian, t/s | 86.95 / 77.72 / 76.67 | 86.31 / 77.16 / 76.11 | 85.57 / 76.87 / 75.97 |
| 1500 tokens after 24k / 96k, t/s | 78.87 / 88.88 | 78.38 / 88.04 | 78.05 / 87.02 |
| prompt of 24k / 96k, t/s | 472 / 461 | 455 / 439 | 455 / 439 |
| VRAM at the end, MiB | 12071 / 12085 | 11859 / 11873 | 11667 / 11681 |

- **All 14 texts are identical.** ~0.2-0.5 ms per round instead of the limit of 5 ms. Step passed.
- The prompts pay ~80 ms per 1024 tokens at 24k and ~110 at 96k (from the speeds). The copy of the cells explains ~12 and ~47 of it (calculated), so ~65 ms are the writes of the new cells to the RAM, single bytes over PCIe. Next step: write them through VRAM.

### 256k, first run: 36 of 36 answers right, 64-72 t/s at 240k (`bench/ab251.sh`, 2026-12-26)
- `-c 261888 -ub 512`, K/V of the target in host RAM, table of 300 MiB, one draft with the stock head. Questions over several documents of one long text (`bench/tasks.py`), 12 per depth:

| tokens in the prompt | right | prompt, t/s | answers, t/s |
|---|---|---|---|
| 86038 | 12 of 12 | 373 | 70-78 |
| 179092 | 12 of 12 | 345 | 65-73 |
| 241956 | 12 of 12 | 334 (12 min) | 64-72 |

- No error, 12096 of 12206 MiB at most, 71 C after the answers. Host: 2.6 GB used by processes, ~10 GB available.
- `-ub 512` because of the VRAM; at 100k `-ub 1024` is ~20 % faster on prompts. Still open: images, rollbacks and repeated prompts at this size.

### 256k with `-ub 1024`: prompts 27 % faster, then a crash (`bench/ab254.sh`, 2026-12-26)
- New: the new cells are quantized in VRAM and written to the RAM 16 bytes per thread; the scores in slices (0138) make room for `-ub 1024`; the K/V of the next attention layer are copied while the layers in between run.
- `-c 102400`, K/V in host RAM: prompts **455 -> 467 t/s at 24k, 439 -> 453 at 96k** (469 / 461 with K/V in VRAM). All 14 texts identical. The copy ahead gave nothing here (467 / 453 without it, too).
- `-c 261888`: a prompt of 179092 tokens at **439 t/s** instead of 345 with `-ub 512`; 474 t/s up to 50k, ~406 between 147k and 172k. At most 12000 MiB.
- **Crash at the second question:** "capturing stream has unjoined work". A prompt batch without outputs skips the last attention, so its copy ahead was still open when a decode graph was captured. Now such a copy is waited for before a capture or a replay; checked in `bench/ab257.sh`.
- Short chats lost 5 % in this test because the dense kernel (below 4096 cells) copies the whole layer in every round. With K/V in host RAM the cell lists are now used at any depth, as in `ab247`.

### Closed: gate + up + SwiGLU in one prompt kernel (A37, 2026-12-26)
- The SwiGLU launch takes 7.6 ms per 1024 tokens (profile of 0136), its buffers ~7 ms (calculated): 15 ms of 2165 at best, below the limit of 20.

### Full test of 0137 with the head A1, up to two drafts (`bench/ab250.sh`, 2026-12-26): PASS
- All 17 checks passed, 0 errors, at most 12094 of 12206 MiB, 76 C. Prompts 475 t/s (pp4096), a full 98k prompt 454 t/s, then 71.1 t/s; 15 new tokens in a chat 287 ms; edits 105 t/s at the slowest; 40 of 40 repeated prompts, 30 images.
- **The six standard prompts of `bench/head_test.py` give 75.8 t/s, 2 % less than the stock head with one draft (77.1-77.3).** They are mostly prose: 1.34 drafts per round, 26.1 ms, 1.98 tokens. The +5 % of `ab248` is the mean of ten kinds of text, not of these prompts.
- A second draft costs ~9-10 ms on prose with the adaptive length and 6.6 with always two. Rounds that follow a change of the length seem to be slower; `bench/ab252.sh` measures it.

### 0145: the checkpoints around the last user message are kept: 1.0 s instead of 29 s before the answer (A39, `bench/toolloop.py`, `bench/ab270.sh`, 2026-12-28)
- **Cause of long reading after a new message:** clients and the template cut the thinking and the tool calls of the last turn from the prompt, it then differs from the cache right behind the last user message. The delta net needs a checkpoint before that point, and all of them were newer (4 kept, thinned to one per 8192 tokens). In a day of real use ~25 min of reading, 82130 tokens = 184 s at worst (`bench/reuse.py` on the server log).
- Chat of 13.6k tokens, first turn with 12 tool calls (22.4k), then a second message. Tokens read before the answer to it:

| build and flags | client sends the thinking back | client sends the final answers only |
|---|---|---|
| 0144, 4 checkpoints, `--no-reasoning-preserve` | 21962, 46.8 s | 13593, 29.4 s |
| 0144, 16 checkpoints, `--reasoning-preserve` | **27, 0.4 s** | 13593, 29.4 s |
| 0145, 4 checkpoints, `--no-reasoning-preserve` | 8493, 19.2 s | **124, 1.0 s** |
| 0145, 8 checkpoints, `--reasoning-preserve` | **27, 0.4 s** | **124, 1.0 s** |

- Both are needed: the flag for clients that send the thinking back (coding agents), the patch for those that do not. More checkpoints alone do not help the second kind.
- A first version kept only the checkpoint in front of the last user message; the useful one is behind it. A checkpoint is 70 MiB of host RAM, 8 instead of 4: +240 MiB.
- 0146 = port of upstream #35898: the outgoing chat is also saved to the prompt cache when both chats share a long beginning. Matters only with a prompt cache (A38).

### Disk cache for chats at 400k with K/V in host RAM (A38, `bench/ab271.sh`, `bench/ab272.sh`, 2026-12-28)
`--cache-ram 512 --cache-disk DIR`, 8 checkpoints, `--reasoning-preserve`, SATA SSD. Seconds before the first token:

| step | without | with |
|---|---|---|
| back to a chat of 86k tokens | 187 | **2.8** |
| the same after a restart of the server | 187 | **5.4** |
| back to a document of 380k, another question, 0146 | ~1000 | 1007 (state loaded, no usable checkpoint) |
| the same with **0147** | ~1000 | **9.0**, after a restart 15.1 |
| leaving the 380k chat for one of 18k | 62 | 28 |

- **0147:** the file only had the checkpoints of the last request, the system prompt and the last user message. With several questions about one document the needed one belongs to an earlier request.
- Two chats with a common system prompt of 9k tokens (`bench/sharedbegin.py`, 0146): every return reads 13-15 tokens in 0.3 s.
- Size: 0.5 GB for a chat of 18k tokens (mostly checkpoints), ~4.5 GB for one of 380k. Leaving a 380k chat takes 16-27 s of writing.
- Second document of 380k: 12 of 12 answers right (the first one 11 of 12): the misread digit of 2026-12-27 looks like chance. At least 7848 MiB of host RAM available, 12037 MiB of VRAM.
- `test-server-component`: 3 of 472 checks fail, all in "shared". They need two files with different time stamps, written directly after each other, so probably equal stamps on this rig; not checked on the tree before 0145.

### Full test of 0147 at 400k with two drafts, 8 checkpoints and `--reasoning-preserve` (`BIG=2 NMAX=2 bench/fulltest.sh`, 2026-12-29): PASS
- Prompts 472.6 t/s (pp4096), 380k prompt 379 t/s, then 61.8 t/s; decode 78.9 t/s; 15 new tokens in a chat 293 ms; edits 105.7 t/s at the slowest; 40 varied requests, 30 images, 0 errors, at most 11968 MiB, 77 C.
- In production with the disk cache (limit 20 GiB). Checked on the service: return to a chat reads 13-15 tokens in 0.3-0.7 s; back to an image chat 0.4 s instead of 12.8 (`bench/imgswitch.py`), the image is not encoded again.

### Neutral: workaround for the unroll bug of nvcc <= 12.6 (A41, upstream #36042, `bench/unrollfix.py`, `bench/sasscmp.py`, 2026-12-29)
- cudafe++ drops `#pragma unroll` right behind a discarded last branch of an `if constexpr`. `unrollfix.py` finds 16 such places in our tree, two of them in our q8 kernels (`kepler_gemv_q8r_t2`, `..._t2_multi`), and puts `(void) 0;` in between.
- Machine code before and after (cuobjdump, all 56 object files with a changed source): **0 of 282 kernels in `kepler-gemv.cu` differ**. 624 kernels elsewhere differ only in a line number, 224 `flash_attn_tile` kernels in the order of a few instructions, with the same count and the same use of local memory. The compiler unrolls these short loops without the pragma.
- No speed test needed, not integrated.

### Core clock: what a faster K40m alone would give (`bench/ab269.sh`, `bench/clk.sh`, 2026-12-28)
| K40m / K40c, MHz | pp4096 | tg128 | server |
|---|---|---|---|
| 875 / 875 | 475.4 | 57.08 | 77.7 |
| 810 / 875 | 447.2 | 54.05 | 73.2 |
| 745 / 875 | 416.7 | 50.17 | 68.2 |
| 875 / 875 again | 474.2 | 57.04 | 77.7 |

- Lower clocks tested to extrapolate upwards (est., nothing flashed): K40m alone at ~950 MHz ~81-82 t/s (+4-6 %), above that it waits for the K40c. Both at 1000 MHz ~86, at 1050 ~89.
- The K40c ignores lower application clocks (875 MHz under load whatever `nvidia-smi -ac` says), so its half of the test is missing. `nvidia-smi -acp UNRESTRICTED` had no effect either, the test runs as root.
- 12032 MiB of VRAM per card written and read back: 0 errors.

### Runtime A/B at 400k (`0147`, `NMAX=2`, head A1, `/opt/llm/tmp/dedup/rt_ab.sh`, 2026-12-29)
- 40 prompts (`draftlog.py`, 10 text kinds) + 6 standard prompts (`head_test.py`), `-c 409600 --cache-ram 0 --ctx-checkpoints 4`:

| variant | 10-text mean, t/s | `head_test`, t/s | acc | peak VRAM, MiB | verdict |
|---|---|---|---|---|---|
| `KG_GRAPH_MAX_INST=200`, `KG_AR_FMT=0` (base) | 85.35 | 78.50 | 73.4 % | 11960 | baseline |
| repeat of baseline | 85.48 | 78.68 | 73.4 % | 11960 | noise +-0.13 t/s, all 6 hashes identical |
| `KG_GRAPH_MAX_INST=400`, `KG_AR_FMT=0` | 85.56 | 78.85 | 73.4 % | 12083 | neutral (+0.17 %), not worth +123 MiB -> **closed** |
| `KG_GRAPH_MAX_INST=200`, `KG_AR_FMT=1` (FP16 AR) | **83.11** | **76.23** | 72.3 % | 11960 | **-2.7 / -3.0 % slower** (breaks `hc_site` F32 fusion) -> **closed** |

### Closed: expert dedup A5 (`px_dedup*.cu`, `test_a5_i2f.cu`, `ab_step12.sh`, 2026-12-29)
- Standalone Kepler microbench on both cards refuted `smem` (`LDS.128`) and `__ldg` (`LDG.128`) for `x` (1.5-2.25x slower; `q4_K down` 49.0 -> 110.5 us at 0 spills), `kx8` (1.5-2.3x slower), and `half2`-packed `x` (spills and `F2F` overhead).
- Register-resident pair-dedup (`kx_glu_pair<0,10>`, 96 regs, 0 spills, 4-insn `__ballot_sync` pairing, with `0110` I2F, bit-identical `rel 0.0e+00`) beat `0110` prod on synthetic IDs (21 / 35 / 44 % overlap for `NT=2/3/4`):
  - K40m (`iq4_xs` GLU, cold): `NT=2` 84.34 -> 82.28 us (-2.4 %), `NT=3` 121.10 -> 112.00 us (-7.5 %), `NT=4` 157.82 -> 140.14 us (-11.2 %).
  - K40c (`iq4_xs` GLU, cold): `NT=2` 75.04 -> 67.78 us (-9.7 %), `NT=3` 106.52 -> 89.74 us (-15.8 %), `NT=4` 137.89 -> 111.82 us (-18.9 %).
- End-to-end `llama-server` A/B (`ab_step12.sh`, `0147`, `-c 409600`, `NMAX=2`, `head_test.py`, all 6 prompt hashes identical):
  - `base_a / base_b`: 79.11 / 78.88 t/s (mean 79.00, 11896 MiB).
  - `KG_XPAIR=1` (`NT=2..4`): 79.10 t/s; `KG_XPAIR=2` (`NT=3..4`): 79.15 t/s (+0.15 t/s, within noise). Real Qwen4 2-3 token expert overlap (~15-20 %) and 60 % 1-draft rounds leave too little gain -> **closed at `NMAX=2`**.

### Closed: larger meta graph cache & `alloc_buffer` STC slots (`ab_step12.sh`, 2026-12-29)
- Raising `MAX_GRAPH_CACHE` 6 -> 12 and `alloc_buffer` `n_stc_slots` 2 -> 12 in `ggml-backend-meta.cpp` (`head_test.py`, `-c 409600`, `NMAX=2`):
  - Instrumented `[meta_cache]` counters: `hits=3434, rebuilds=166, epoch_evict=0` **identical** for `(6, 2)` and `(12, 12)` — all 166 rebuilds are new graph UIDs, zero cache evictions occur today.
  - Speed & VRAM: `79.11 / 78.88` (base, 11896 MiB) vs `78.67 t/s` (`meta_12`, 11945 MiB, +49 MiB VRAM, -0.3 %) -> **closed**.

### Closed: `cuBLAS` `2048 x 1024 x 2048` diagnostic (`cublas_diag.cu`, 2026-12-29)
- Clean idle K40m / K40c (`0099` `NN`): `2048x1024x2048` 2.641 ms (3.25 TFLOPS) / 2.764 ms (3.11 TFLOPS, 4.6 % gap, not 19 %); `4096x1024x2048` 5.227 / 4.821 ms; `6144x1024x2048` 7.500 / 6.927 ms. `NN pad +16` and `2 x N/2` split are slower -> **closed**.

### Microbench: multi-block coalesced `float4` top-k for 256k-400k (`bench_topk_mb.cu`, 2026-12-29)
- `k_top_k_sampled` (`0144`) is 30,848 bytes (inlined fallback, 4x L1 I-cache), reads stride-8 scalar, and launches only `nrows = 2..3` blocks on 15 SMXs.
- Compared exact `0144` against single-block `float4` and 3-stage multi-block `float4` (`k_mb_sample -> k_mb_scan(G blocks/row) -> k_mb_finish`, 32-36 regs, 0 spills, `bad_rows=0`), K40m (K40c within 1 us):

| `ncols` (context) | `nrows` | `0144` prod, us (10 layers) | 1-blk `float4`, us | multi-block `G=30`, us (10 layers) | gain |
|---|---|---|---|---|---|
| 25000 (100k) | 2 / 3 | 66.7 / 66.8 (0.67 ms) | 72.0 / 72.0 | 62.2 / 62.4 (0.62 ms) | -7 % (-0.05 ms) |
| 64000 (256k) | 2 / 3 | 92.7 / 93.0 (0.93 ms) | 109.6 / 110.4 | 70.5 / 73.2 (0.71-0.73 ms) | -24 % (-0.21 ms) |
| 95000 (380k) | 2 / 3 | 121.9 / 122.0 (1.22 ms) | 143.7 / 143.9 | **80.4 / 83.1 (0.80-0.83 ms)** | **-34 % (-0.41 ms)** |
| 102400 (409k) | 2 / 3 | 122.7 / 123.4 (1.23 ms) | 149.9 / 150.7 | **79.0 / 82.3 (0.79-0.82 ms)** | **-36 % (-0.44 ms)** |

- Also establishes that `0144` top-k takes `1.23 ms` at 380k-409k (not `~3.1 ms` estimated in the 2026-12-29 report), so the largest remaining 380k decode cost (`~3-3.5 ms` of the `78.9 -> 61.8 t/s` drop) is mirrored `kepler_qsa_index_dec_f16` (A42).
- Hot decode kernel code sizes (`codesize.py` on `0147`): `k_top_k_sampled` 30848 B, `kepler_hc_site_q8r<2,2,true>` 14784 B, `kepler_hc_site_q8r<3,1,false>` 10688 B, `kepler_gemv_q8r_t2_multi<...,3,true>` 9728 B, `gated_delta_net_cuda<128,false,false,true,4,true>` 8448 B (only 256 B over 8 KiB L1 I-cache).

### Confirmed lossless: A43 merged CUDA graphs with short prologue (`a43-merged-graphs.diff`, 2026-12-29)
- Adapts `bench/0112-merged-graphs.diff` to `0147` (`pd.sent = false`, `!ggml_is_token_split`) and fixes all three causes of the earlier `0112` / `draftlog` regressions:
  1. **Short prologue `KG_GRAPH_FIRST=1`:** chunk 0 holds `[0, 1)` (~3 us launch) so both GPUs start in parallel before host queues 8-segment chunks (`KG_GRAPH_MERGE=8`, driver 470 sweet spot; chunks >= 16 and geometric ramp were slower: `merge20_f1 78.85`, `merge80_f1 78.47`, `ramp_16 79.07`, `ramp_64 78.95` vs `merge8_f1 79.62`).
  2. **Exact `total_weight` + small-first LRU eviction:** storing exact `n_seg` (instead of `ceil(n_seg/n_chunks) * n_chunks = 88`) and preferring to evict small unmerged graphs (`draft` / SAM catch-up) when `n_new < 16` stops ping-pong eviction of entire 80-subgraph target widths (`code/mixed/json/math` went from `83.2 -> 85.96 t/s`; evictions dropped 8.8x: `24990 -> 2838`).
  3. **Capture-both-before-launch:** captures and instantiates both GPUs for each chunk before calling `cudaGraphLaunch` on either, removing cross-GPU PCIe spin-wait during `cudaGraphInstantiate`.
- End-to-end A/B (`0147`, `-c 409600`, `NMAX=2`, head A1, all 6/6 `head_test` SHA-256 hashes bit-identical):
  - **`head_test.py` (6 prompts, clean, no `MEM_LOG`):** `base_a / base_b` `79.01 / 79.00` -> **`79.54 t/s`** (`+0.68 %`, faster 6/6, VRAM `11896 -> 11895 MiB`); earlier alternating A/B `78.98 ± 0.13` -> **`79.62 / 79.62 t/s`** (`+0.81 %`, `-0.20 ms/round`, `-3 MiB`).
  - **`draftlog.py` (40 prompts, 10 text kinds, with `KG_GRAPH_MEM_LOG=1`):** `base_v2` `85.15 t/s` (`base_a/b` clean `85.42 t/s`) -> **`85.96 t/s`** (`+0.95 %` vs `base_v2`, `+0.63 %` vs clean base, faster or tied on all 10/10 categories: `code 92.45`, `mixed 85.37`, `json 91.06`, `prose 75.69`, `math 92.30`, `code-think 88.29`, `mixed-think 83.41`, `json-think 88.56`, `prose-think 74.09`, `math-think 88.35`; VRAM `11958 -> 11957 MiB`).

### Confirmed lossless: A42 400k QSA speedup (`a42-qsa-shard.diff`, 2026-12-29)
- Three-part lossless optimization for `kepler-qsa.cu` + `top-k.cu` (guarded by `ggml_cuda_has_2gpu_ar()` so `-sm layer` / single-GPU never deadlocks; all new kernels verified `STACK:0 LOCAL:0`: `k_mb_finish` 61 regs, `k_qsa_sync` 9 regs, `k_qsa_merge` 56 regs):
  1. **Dedicated `T=3` decode indexer (`KG_QSA_T3=1`):** `kepler_qsa_index_dec_f16_t3` uses 80/96 regs (6 blk/SMX vs 125 regs / 4 blk/SMX in `<4>`), bit-exact (`err 0.0e+00`). Microbench (`bench_qsa_idx.cu`, K40m 10 layers): 380k `4.07 -> 3.00 ms` (`-1.07 ms`), 409k `4.38 -> 3.22 ms` (`-1.16 ms`).
  2. **Multi-block coalesced `float4` top-k (`KG_TOPK_MB=1`):** `k_mb_sample -> k_mb_scan(G=30) -> k_mb_finish` with exact tie-breaking by `~col` + 9-stage `kg_bitonic_sort_512` in smem (preserves exact ascending cell order required by `top_k_lists_kernel`).
  3. **45/55 sharded QSA decode + 4 KB/tok pinned-RAM merge (`KG_QSA_SHARD=45`):** for `nrows <= 4, ncols >= 16384`, K40m scores `[0, 45%)` and K40c scores `[45%, 100%)` (balancing K40c's ~18 % faster indexer), exchanges top-512 `{key, col, val}` via mapped pinned host RAM (`volatile` + double `__threadfence_system()` + `ld.global.cv`), and merges into exact global top-512 on both cards. Microbench `bench_qsa_idx.cu` K40m 380k `T=3`: `4.07 -> 1.57 ms` (`-2.51 ms`), 409k `T=3`: `4.38 -> 1.68 ms` (`-2.71 ms`). Standalone 2-GPU unit test (`test_qsa_2gpu.cu`, 20 iters x 2 devs x 3 rows x 512 K including 95 % zero ties & `-inf` tails): `0 / 61,440` mismatches.
- End-to-end `llama-server` A/B (`0147`, `-c 409600`, `NMAX=2`, head A1, 100 % bit-identical SHA-256 hashes across every variant):
  - **386k steady-state** (64-tok warmup + `512 + 512 = 1024` steady tokens, identical hashes `26ea7bf5 / f2df1ef1 / b3128105`, identical `acc=69.9/71.3 %`, `len=1.88/1.92`):
    - `base_a / base_b`: `61.18 / 60.46 t/s` (mean **`60.82 t/s`**, `t2` `61.59 / 61.53 t/s`, `11888 MiB`).
    - `t3_only` / `t3_mb` / `shard_50` (earlier `t2` @ 386k, `base 61.00`): `61.61` (`+0.61`) / `62.23` (`+1.23`) / `64.48 t/s` (`+3.48 t/s`).
    - **`sh45_m8f1` (`A42` 45/55 + `A43` `merge=8, first=1`):** **`65.28 t/s`** steady (**`+4.46 t/s`, `+7.3 %`**; `t2` **`65.75 t/s`**, **`-1.98 ms/round`**; `warm` `43.76 -> 46.13 t/s`; `11890 MiB`, `+2 MiB`).
    - **`sh50_m8f1` (`A42` 50/50 + `A43` `merge=8, first=1`):** **`65.07 t/s`** steady (`+4.25 t/s`, `+7.0 %`; `t2` `65.59 t/s`).
  - **100k steady-state** (`99,854` tokens, `v2`, identical hashes `3c4913fe / 98a67355`): `warm` `51.79 ->` **`58.08 t/s` (`+12.1 %`)**, `t1` (512 tok) `74.10 ->` **`74.54 t/s`**.
- **Full 400k production test (`BIG=2 NMAX=2 MODEL=tmp-Mix-head.gguf bench/fulltest.sh`, commit `7eabecb`, patches `0001-0149`, 2026-12-29): 17/17 PASS -> deployed to `/opt/llm/serve/bin`:**
  - `pp4096 474.26 t/s`, `decode (head_test) 79.42 t/s`, `13/13` repeated prompts, `15-tok turn 296 ms`, **`380k prompt 379 t/s` -> needle found (`1/1`) -> decode after it `66.3 t/s`** (up from `62.0 t/s` on `0144`/`0147`), restored checkpoints `1/1`, aborted prompts `1/1`, logprobs `1/1`, `40/40` varied requests, code edits slowest `105.21 t/s`, `30/30` images, `0` server errors, peak VRAM `11978 MiB` (<= 12150), max temp `76 C` (<= 78).

### Closed: A44 `INT8` `kpool` for speed (`bench_qsa_idx.cu`, 2026-12-29)
- Tested `INT8` pooled indexer keys (`132 B/key`, `cvt_s8` + scale) vs `F16` (`256 B/key`) at 380k `T=2` on Kepler (`bench_qsa_idx.cu`): **`197.5 us` (`INT8`) vs `184.6 us` (`F16`) — `-7 %` SLOWER on Kepler** due to `I2F` throughput limit. Closed for speed (only a VRAM-saving option if ever needed).

### Closed (Colab L4, 2026-12-29): R7 `DFlash2` with upstream fixes (`6d44fea7e`, `e24105dc9`)
- Re-tested stock upstream `DFlash2` with fixed target features and draft vocabulary on our abliterated target across the 24 prompts: at `n_draft=2` `p1 = 68.6 %`, **`p12 = 48.9 %`** (below the 50 % Kepler break-even), `2.18` tok/round vs `v3` (`79.6 %`, `56.8 %`, `2.36` tok/round). Ties `v3` on code/thinking, lags on JSON/English, and collapses on Russian (`48 %` vs `72 %`); `n_draft=3` drops `p12` further to `45.9 %` -> **closed**.

### Closed (Colab L4, 2026-12-29): A12 `FWHT-256` (`Q4_0 b64` & `Q4_1 b128`) vs `IQ4_XS`
- Frozen- and free-routing KLD vs BF16 on `gate/up 16-23` (values x1000 vs `IQ4_XS`, plus = worse):
  - `FWHT-256 + Q4_0 (b64)`: median KLD `+0.09 ± 0.02`, trimmed 99 % `+0.54 ± 0.04`, dNLL `-0.7 ± 0.7` -> **closed**.
  - `FWHT-256 + Q4_1 (b128)`: median KLD `+0.12 ± 0.03`, trimmed 99 % `+0.71 ± 0.05`, dNLL `-1.9 ± 0.6` (dNLL did not reflect quality here; more accurate `Q4_K` also had worse dNLL than `IQ4_XS`) -> **closed**.
- `B-UD35`: confirmed Unsloth has not published a v3.5 imatrix yet.

### Passed quality gate (Colab L4, 2026-12-29): A9 mixed KV `K=q8_0, V=q4_0` (GO) & `V=q5_0` (backup)
- Frozen-routing KLD vs `F16` KV on 32k & 98k documents (with QSA Hadamard rotation active as in `0127`, values x1000; dNLL vs `q8/q8`) + 96 long-document QA questions (24 at 32k + 12 + 60 at 98k):
  - `q8_0/q8_0`: median KLD `0.09`, trimmed 99 % `0.55`, QA **92/96** (24/24 + 8/12 + 60/60).
  - `q8_0/q5_0`: median KLD `0.13` (`+0.03 ± 0.01`), trimmed `0.75` (`+0.20 ± 0.02`), dNLL `+0.4 ± 0.5`, QA **93/96** -> **GO (backup)**.
  - **`q8_0/q4_0`**: median KLD `0.22` (`+0.13 ± 0.05`), trimmed `1.33` (`+0.78 ± 0.06`), dNLL `+1.2 ± 0.3`, QA **95/96** (zero regressions where `q8/q8` answered right) -> **GO**.
- **Critical constraint:** keep KV Hadamard rotation ON (do NOT set `LLAMA_ATTN_ROT_DISABLE`; without rotation `q4_0` dNLL more than doubles from `+0.0012` to `+0.0027`).

### Verified on 2x Tesla K40 (ready for owner OK): A9 mixed KV `K=q8_0, V=q4_0` (`a9-kv-vq4.diff`, 2026-12-29)
- Implemented native `V=q4_0` support on top of `0149` (5 files, `+195/-61` lines; zero header changes; `-ctv q8_0` remains 100 % bit-identical to `0149`):
  - `kepler-qsa.cu`: exact `0x4B000000` `PRMT+LOP+FADD` `kq_decode_q4_0` (zero `I2F`, standalone `16,384`-value test `max_err = 0.000e+00`, `bad = 0`), templated `kepler_qsa_pp_q8_0<bool V_Q4_0>` and `kepler_qsa_dec_q8_0<bool V_Q4_0>` with branchless single-pointer unified `kq_load_ptr` (exploiting identical `(off & 2)` parity of `q8_0` 34 B and `q4_0` 18 B blocks). `kepler_qsa_dec<true>`: `REG:126 STACK:0 LOCAL:0` (`LDG=54, BRA=8`, 2 fewer regs than `q8_0`). (V1 with `if (same)` inside the unrolled `k` loop inflated SASS to `LDG=86, IMUL=271, BRA=24` and slowed `pp1024 @ d8192` to `415.8 t/s` / 380k prefill to `352 t/s`; branchless `kq_load_ptr` V2/V3 restored `pp1024 @ d8192` to `457.9 ± 8.2` vs `q8_0` `463.8 ± 8.3 t/s` and 380k prefill to **`378.9 t/s`**.)
  - `kepler-kvtier.cu` + `llama-kv-cache.cpp`: parameterized `row_k=272`, `row_v=144` (9 `uint4`s for `q4_0`) vs `272` (`q8_0`), bit 16 of `kv_tier_hint` selects `v_q4`; `kt_store<*,144>` (`REG:13 STACK:0`), `kt_fill<144>` (`REG:31 STACK:0`).
  - `fattn.cu` + `fattn-tile.cu`: native `kepler_qsa_pp/dec` dispatch for `kv_rows && !mask` with `need_f16_K/V = false` in `ggml_cuda_flash_attn_ext_get_alloc_size` (avoids ~800 MiB F16 scratch OOM at 400k).
- **Numerical parity (`V=q4_0`, 32 greedy tokens):** `kepler_qsa_dec/pp<true>` vs stock dense-mask `fattn-tile F16` fallback: **32/32 identical token IDs & text** (`first_diff = 1.63e-3`, `mean_diff = 1.05e-2`); V2/V3 vs V1: **`max_diff = 0.00e+00`** (bit-exact).
- **End-to-end 2x K40 benchmarks (`-c 409600`, `KG_KV_HOST=1`, `NMAX=2`, head A1):**

| test | `q8_0 / q8_0` (`slot=300 MiB`) | `q8_0 / q4_0` (`slot=300 MiB`) | `q8_0 / q4_0` (`slot=230 MiB`) | delta (`q4_300` vs `q8_300`) |
|---|---|---|---|---|
| **Pinned KV host RAM (2 cards)** | `4250 MiB` (`2125`/card) | **`3250 MiB`** (`1625`/card) | **`3250 MiB`** (`1625`/card) | **`-1000 MiB` (-1.0 GiB)** |
| **Hot VRAM slots / layer** | `56,952` cells | **`74,748` cells** | `57,100` cells (`-73 MiB` VRAM) | **`+31.2 %` hot slots** |
| **`draftlog.py` (40 prompts, 10 categories)** | `85.56 t/s` (`28.02 ms/r`, `2.407 tok/r`) | **`85.79 t/s`** (`28.03 ms/r`, `2.415 tok/r`) | — | **`+0.23 t/s`** (tied/faster; `code 92.43`, `json 93.09`, `math 92.74`) |
| **`head_test.py` (6 prose prompts)** | `79.72 / 79.56 t/s` (`25.45 ms/r`, `73.4 %`) | `77.93 t/s` (`25.1 ms/r`, `72.1 %`) | `77.82 t/s` (`25.1 ms/r`, same 6 hashes) | `-0.35 ms/round` faster, `p1` trajectory variance |
| **380k `longtest.py` prefill** | `379 t/s` (`1003 s`, `0149`) | **`378.9 t/s` (`1003 s`)** | — | **exact parity** (`0 s` penalty) |
| **380k `longtest.py` needle & decode** | `1/1`, `66.3 t/s`, `11978 MiB` | **`1/1`, `65.7 t/s`, `11942 MiB`, `72 C`** | — | `-36 MiB` VRAM, `+1.0 GiB` free RAM (`10039 MiB` avail) |
| **380k 3-depth multi-turn (10% / 33% / 90%)** | — | **3/3 needles (`COBALT-4102`, `PAPRIKA-7731`, `SAFFRON-9918`)**, **`68.03 / 68.54 / 68.93 t/s`** | — | 0 errors across cold RAM + hot VRAM depths |

- **Full 400k production test (`BIG=2 NMAX=2 CTV=q4_0 MODEL=tmp-Mix-head.gguf bench/fulltest.sh`, commit `219e9f9`, patch `0150`, 2026-12-29): 17/17 PASS -> deployed to `/opt/llm/serve/bin` with `-ctv q4_0`:**
  - `pp4096 476.39 t/s` (was `474.26`), `decode (head_test) 77.96 t/s`, `13/13` repeated prompts, `15-tok turn 293 ms` (was `296`), **`380k prompt 381 t/s`** (was `379`) -> needle found (`1/1`) -> decode after it `65.7 t/s`, restored checkpoints `1/1`, aborted prompts `1/1`, logprobs `1/1`, `40/40` varied requests, code edits slowest **`107.26 t/s`** (was `105.21`), `30/30` images, `0` server errors, peak VRAM `11978 MiB` (`<= 12150`), max temp `76 C` (`<= 78`).
  - Live service verification (`:8080`, `mmproj` + `--cache-ram 512` + `--cache-disk`): `OK-0150-VQ4` at `92.6 t/s`, `11833 MiB` VRAM, `3530 MiB` shared pinned RAM (`-1.0 GiB` vs `0149`), `9478 MiB` host RAM available; `0149` backed up as `*-20261229-0149`.

### Closed: upstream `#36036` `dsv4_hc_pre_vec` `float4` & PCIe `MaxReadReq=4096` (2026-12-29)
- **`dsv4_hc_pre_vec` (`float4`, adapted from upstream `#36036`, `e7cf04479`):** A/B/A/B on `llama-bench pp4096` (`-ctv q4_0`): `KG_HCPRE_VEC=0` `476.50 / 477.91` (mean `477.21 t/s`) vs `KG_HCPRE_VEC=1` `477.80 / 474.56` (mean `476.18 t/s`) -> **neutral** (Qwen4 uses fused `affine` F32 `dsv4_hc_pre`; reverted cleanly to `219e9f9`).
- **PCIe `MaxReadReq` `512 -> 4096 B` (`setpci` `CAP_EXP+0x08.w` `2930/2910 -> 5930/5910` on both K40s):** `head_test.py` (`0150`, `-c 409600`, `NMAX=2`, `-ctv q4_0`): `512 B` `77.78 t/s` (`25.2 ms/r`) -> `4096 B` **`77.78 t/s`** (`25.2 ms/r`) -> restored `512 B` `77.73 t/s` (`25.2 ms/r`) -> **0.00 t/s delta, closed**.

### Deployed lossless: A45 GPU-streamed `mmproj-F16` reusing `kepler-kvtier` VRAM table (patch `0151`, commit `4bf6d03`, 2026-12-29)
- **Design (5 files, `+265/-12` lines, `KG_MMPROJ_TIER=1`):** `mmproj-F16.gguf` (`857.6 MiB`, largest weight `mm.0.weight = 40.50 MiB`, 27 ViT layers, `head_dim=72` running on native Kepler `fattn-tile` FlashAttention) lives in pinned host RAM (`KT_HINT_MMPROJ_WEIGHTS`); the `120.1 MiB` ViT compute buffer aliases `kepler-kvtier`'s `d->tab` VRAM table (`KT_HINT_MMPROJ_COMPUTE` across all 3 `mtmd_subcontext` reserve sites -> **`0 MiB` extra startup VRAM**, `11559/11559 MiB`), and the top `48 MiB` of `d->tab` stages each op's weights via async H2D in `ggml_cuda_compute_forward` (following `view_src` chains). Disables CUDA graph capture & op fusion on `mmproj` graphs, clears KV cache tags via `kt_forget` on begin, and destroys `mtmd`'s separate `cublasHandle`/`cublasWorkspace`/`cublasLtHandle` + resets pools on end.
- **At `KG_KV_SLOT_MIB=250` with `V=q4_0`:** 1 full 400k layer = `162.6 MiB <= 250 MiB`, `mtmd` compute+stage = `168.1 MiB <= 250 MiB`, hot KV VRAM slots = **`62,144` cells/layer** (`+9.1 %` vs `0149`'s `56,952`).
- **Measured 100 % lossless image speedup (`mmproj-F16.gguf`):**
  - `512x384` (`216-229` tok): CPU `12.2 s` (`14.6 s` total) -> **`1.9-2.4 s`** (`4.2-4.8 s` total, **`5.1-6.4x` faster**).
  - `1600x1200` (`996` tok): CPU `69.8 s` (`72.1 s` total) -> **`6.9-8.0 s`** (`9.3-10.5 s` total, **`~9-10x` faster**; ViT alone `~67.7 -> ~4.8-5.9 s` = **`~12-14x`**).
  - `imgswitch.py` (`448x448`): `12.8 s ->` **`2.0 s`** (`6.4x` faster).
  - `imgloop.py` (`30` images): `~320 s ->` **`58-63 s`** (`30/30 ok`, `0` failed).
- **Full 400k production test (`BIG=2 NMAX=2 CTV=q4_0 SLOT_MIB=250 MMTIER=1 MODEL=tmp-Mix-head.gguf bench/fulltest.sh`, commit `4bf6d03`, patch `0151`, 2026-12-29): 17/17 PASS in `31m46s` (`4m18s` faster than `0150`) -> deployed to `/opt/llm/serve/bin`:**
  - `pp4096 469.68 t/s`, `decode (head_test) 77.28 t/s`, `13/13` repeated prompts, `15-tok turn 294 ms`, `380k prompt 376 t/s` -> needle found (`1/1`) -> decode after it `64.9 t/s`, restored checkpoints `1/1`, aborted prompts `1/1`, logprobs `1/1`, `40/40` varied requests, code edits slowest `106.02 t/s`, `30/30` images, `0` server errors, peak VRAM **`12069 MiB`** (`<= 12150`, `137 MiB` free after 380k + 30 images), max temp `76 C` (`<= 78`).
  - Live service verification (`:8080`, `KG_KV_HOST=1 KG_KV_SLOT_MIB=250 KG_MMPROJ_TIER=1`, no `--no-mmproj-offload`): text `OK-0151-MMTIER` OK, **`512x384` image `prompt 216 tok 1.9 s` (`total 4.3 s`, `gen 81.6 t/s`, `draft 137/112`)**, VRAM `11903 / 11809 MiB` (`55 / 51 C`), host RAM `shared 4388 MiB`, `available 9118 MiB`; `0150` backed up as `*-20261229-0150`.

### Closed (Colab A100, 2026-12-30): MTP `blk.40` retrain (`A1 K=1`, `A2 K=2 1/0.25`) & EAGLE-3 (`B h2+h20+h37`)
- Trained 3 variants on `245k` on-policy tokens (40k val, `blk.40` non-expert weights only; experts & `lm_head` frozen) and evaluated across 120 control prompts (code, JSON, EN, RU, thinking) + 24 math + 24 `head_test2` at `T=0` and `T=0.6` (`research/2026-12-29-post-0151-research.md`):
  - **Working old `headA1` (already deployed):** `p1 = 80.1 %`, **`p12 = 59.6 %`**, **`2.397 tok/round`** (`NMAX=2`, RU `2.188`, `T=0.6` **`2.375`**) — **BEST, keep deployed**.
  - `v3` ref: `79.8 % / 57.2 % / 2.371 tok/r` (`T=0.6` `2.352`); stock head (Mix-33G): `81.3 % / 36.6 % / 2.179`; Unsloth head: `77.4 % / 56.9 % / 2.343`.
  - **`A1` (`K=1`, KL / KL+LK, LR `5e-5` & `1e-5`):** `p1 = 81.4 %`, `p12 = 37.0 %`, `2.184 tok/r` (`NMAX=1` `1.824` vs stock `1.823`; val `p1` `83.01 -> 83.06 %`, LK neutral) -> **CLOSED** (single-layer `p1` saturated at stock `81.3 %`).
  - **`A2` (`K=2`, `1/0.25`, Q8_0):** `p1 = 80.1 %`, `p12 = 56.4 %`, `2.365 tok/r` (`T=0.6` `2.350`) -> **CLOSED** (trails `v3` & working `headA1`).
  - **`B` (EAGLE-3 `h2+h20+h37`, shared `6144->2048`):** `p1 = 79.3 %`, `p12 = 55.8 %`, `2.351 tok/r` (`T=0.6` `2.329`) -> **CLOSED** (worse than `A2` & `headA1`).

### Closed on analysis (post-0151 Deep Research, 2026-12-29)
- **`IQ4_XS -> q8r` hot-expert repacking (`130-200 MiB` free VRAM):** 2.00x byte barrier (`1088` vs `544 KiB`/exp -> fits `<= 185` of `12,288` experts), flat Zipf (`alpha ~ 0.86-0.93`) + tiny cross-domain Jaccard (`0.032-0.085`) -> `< 0.15 ms/r` static, `+0.05..+0.10 ms/r` slower in LRU, steals `37k-50k` hot KV slots.
- **`K=0` skip before `blk.40`:** break-even `p1 < 31.98 %` (already closed in `ab181 <= +0.15 %`).
- **Lossless cold-KV compression (`KVTC`/`CacheGen`/`PanoSpec`) & cross-layer QSA indexer inheritance:** Hadamard `q8/q4` KV already near max entropy; 3 intervening GDN layers break cross-layer indexer recall.

### 0159: two cells in one row of the KV table (bug of 0152), found in the review of 0148-0158 (2026-12-30, deployed)
- **Bug (production 0152-0158):** `kt_pick_victim` returned an empty way before it looked at the call number in `use[]`. Between the CAS on `use[]` and the write of `tag[]` a second warp saw "empty, claimed in this call",
  its CAS (`now -> now`) succeeded, and two cells were copied into the same row. The tag named one of them, K and V were a mix of both, later rounds read them without any error. It needs empty ways, so it came after every prompt that empties the table (> 64 new tokens).
- `kt_store_wa` had the same hole for new cells of one set (only after deleted parts of a chat). Now each row marks the way of its own cell first, then a barrier, then the others take ways without the mark.
- `k_mb_finish` (0155): in the fallback without the shard the selection stayed in shared memory and `dst` was never written. Not reachable with the production flags (`KG_QSA_SHARD=45`).
- **Kernels alone** (`bench/ktrace.py`, 1500 rounds, 1024 cells x 3 queries, 4315 sets): rows with foreign contents K40m 3244 / K40c 3381 -> **0 / 0**, wrong rows read 21 / 9 -> **0 / 0**. 600 rounds with the 15536 sets of production: 370 / 396 -> **0 / 0**.
- **Server** (`bench/kvrace.sh`, 4 prompts of 18-21k tokens in turn, temperature 0, 500 tokens, 4 rounds): 0158 gave another text in **12 of 12** repeats (they part after 115-1128 characters), 0159 the same text in **12 of 12**.
  `KG_DCACHE_KEEP=0` and `1` give the same texts with 0159, so 0157 / 0158 are fine.
- Speed unchanged. `fulltest.sh` (`BIG=2 NMAX=2 CTV=q4_0 SLOT_MIB=250 MMTIER=1`) **17/17**: pp4096 473.7, decode 83.09, turn 269 ms, 380k prompt 377 t/s then 68.0, edits 107.4, images 30/30, 12074 MiB, 76 C. Live on :8080 82.97 t/s.
- **For later tests:** texts of 0152-0158 after long prompts are not a reference. Any change of `kepler-kvtier.cu` has to pass `ktrace.py` and `kvrace.sh`.
- The rest of 0148-0158 was read without another finding: shard conditions of index and top-k agree, the merge reads the peer's slot after the wait without `__ldg`, `can_reuse` covers the KV size, head, rs and pool shapes.

### A59 (rig, 2026-12-31): text loss of the deployed `q4_0_b64` layers 0-23 against the old IQ4_XS file - no loss of +0.038 on our text, the deployed file stays
`llama-perplexity`, `-c 2048 -b 512 -ub 512`, both files on the rig, same texts. dNLL = new minus old, paired per block of 2048 tokens, +-1 SE over blocks (`llama-perplexity` scores the second half of each block).

| text | blocks | PPL old | PPL new | dNLL | blocks worse |
|---|---|---|---|---|---|
| RU | 19 | 6.6270 | 6.6636 | +0.0055 +- 0.0044 | 11/19 |
| JSON / tool calls | 40 | 3.5253 | 3.5287 | +0.0010 +- 0.0010 | 22/40 |
| code | 40 | 1.8598 | 1.8594 | -0.0002 +- 0.0011 | 20/40 |
| EN | 40 | 5.5662 | 5.5796 | +0.0024 +- 0.0017 | 24/40 |
| all | 139 | | | +0.0017 +- 0.0009 | 77/139 |

- No single text is outside 2 SE. All together the new file is worse by about 0.2 % PPL, just under 2 SE: if there is a loss, it is ~20 times smaller than the +0.038 of the Colab session. RU is the least certain (19 blocks, up to about +0.015).
- **Why Colab saw +0.038 is not explained.** Its corpus also has reasoning and math, which were not in this test, and it computes the format in PyTorch, not with the K40 kernel.

### C2 step 2c / C2+ (Colab A100, 2026-12-31): `Q4_K` -> `Q4_0 b64` in layers 24-39 - FAIL, `Q4_K` stays
KLD and dNLL x1e-3, new minus `Q4_K`, +-1 SE over documents. Layers 0-23 = the deployed files in both, reference = `gate/up` 24-39 in F16, 64 documents, JSON 128. Reported by the Colab session.

| | routing | median | trimmed 99 % | dNLL, 128 JSON |
|---|---|---|---|---|
| all 16 layers | frozen | +0.072 +- 0.016 (0.897 -> 0.969) | +0.66 +- 0.08 | +6.6 +- 1.0 |
| all 16 layers | free | +0.159 +- 0.023 (1.582 -> 1.741) | +0.95 +- 0.13 | +6.2 +- 1.5 |
| only 26, 37, 38, 39 | frozen | -0.023 +- 0.010 | -0.005 +- 0.033 | +12.3 +- 0.5 |
| only 26, 37, 38, 39 | free | -0.008 +- 0.012 | -0.04 +- 0.06 | +13.1 +- 0.8 |

- The output error is the same as `Q4_K` on average (0.75-1.14 per layer, mean 1.00), the KLD is not: **equal output error does not mean equal KLD.**
- The four best layers hold the KLD but fail the JSON rule. Against F16 that mix is only +2.2 / +1.7, because `Q4_K` itself scores 10-11 better than F16 on JSON. Not a pass: the rule was set before.
- **About the deployed layers 0-23 (step 2b):** on the calibration corpus (agent code, tool calls, reasoning, math, RU, EN) the NLL is 1.908 with them and 1.870 with the old IQ4_XS file (+0.038, 80 blocks of 2048 tokens).
  Same direction as the free JSON dNLL of 2b (+0.033 between the two files). KLD, JSON and tool tests did not show it. Against F16 it was not measured. Checked on the rig: A59 above, not seen on our text.

### C2 step 2b (all 24 layers) and patch 0160: `Q4_0 b64` experts work on the rig, +2.8..3.3 % decode - deployed (2026-12-30)
KLD x1e-3, `gate/up` of layers 0-23 replaced together, reference = the same 48 tensors in F16, 64 documents. Reported by the Colab session, computed on `(q-8)*d`, not on the K40 kernel.

| routing | | median | trimmed 99 % | mean |
|---|---|---|---|---|
| frozen | IQ4_XS | 1.112 | 7.23 | 17.7 |
| frozen | Q4_0 b64 | **1.013** | **6.52** | 15.4 |
| free | IQ4_XS | 5.895 | 62.6 | 111 |
| free | Q4_0 b64 | **5.524** | **59.8** | 106 |

- Paired differences, frozen: median -0.098 +- 0.023, trimmed -0.71 +- 0.16; free: -0.371 +- 0.095, -2.8 +- 0.9. English and Russian gain most, code is equal.
- Reservation: on JSON with free routing the text loss against the reference is +25 +- 15 (IQ4_XS: -8 +- 15). Maybe noise. Therefore the JSON test below.
- **Files checked on the rig** (`bench/q40b64-inject.cpp`): 48 SHA-256 right; against the production (abliterated) model each tensor differs by 0.017-0.022 (squared, relative), so layout, order and base model fit.
- **JSON and tool calls** (`bench/jsontest.py`, 180 tasks with known answers, temperature 0): both files 60/60 tool calls, 59/60 extractions, 60/60 edits. Each fails one extraction, not the same one.
- **Speed,** same server, `head_test`: 81.82 -> **84.56 t/s**, round 24.8 -> **24.1 ms**.
- **0160:** own tensor type `q4_0_b64` (142) instead of the env switch `KG_Q40B64`. A block is a whole row, so nothing can split it. 48 type numbers in the header change, the size does not. The 0159 build refuses the file.
  2 new kernels, no new spills. Same texts and probabilities as the prototype.
- **`fulltest.sh`** (`BIG=2 NMAX=2 CTV=q4_0 SLOT_MIB=250 MMTIER=1`, new weights) **17/17**: pp4096 479.1, decode 83.77 (prototype 84.30), turn 263 ms, 380k prompt 382 t/s then 72.3, edits 108.2, images 30/30, 12084 MiB, 76 C.
- **Live on :8080** (owner's yes): 83.66 t/s, 24.1 ms per round, JSON and tools 30/30, images 30/30, 12031 MiB. The chat cache on disk is tied to the model path, so old chats are read once more.
- `fulltest.sh` had the answer length of the old weights (75 tokens) in its logprobs check and failed once because of that. Now it compares the text with and without logprobs.

### C2 step 2a (Colab L4, 2026-12-30): `Q4_0 b64` + GPTQ without FWHT is not worse than `IQ4_XS` - PASS, small margin
KLD x1e-3, `gate/up` of layers 16-23, reference = the same tensors in F16, 64 documents. Reported by the Colab session, computed on `(q-8)*d`, not on the K40 kernel.

| routing | | median | trimmed 99 % | mean |
|---|---|---|---|---|
| frozen | IQ4_XS | 0.616 | 3.098 | 5.28 |
| frozen | Q4_0 b64 | **0.573** | **2.967** | 5.29 |
| free | IQ4_XS | 2.382 | 19.97 | 35.4 |
| free | Q4_0 b64 | **2.311** | **19.56** | 34.7 |

- Paired differences, frozen: median -0.043 +- 0.010, trimmed -0.131 +- 0.038; free: -0.071 +- 0.023, -0.41 +- 0.26. The gain is in JSON and English; Russian and code are equal within the noise.
- Output error relative to IQ4_XS: plain rounding 1.53, GPTQ 0.84 (0.74 with FWHT): **GPTQ is required, never ship a rounded file.** About half of the scales are negative, the kernel has to keep the sign (`bench/q40b64.diff` does, the files of `q40b64-retype.cpp` have them too).

### Closed: A53, hyper-connection site with 1024 threads per block, and cheaper int8 -> float (`bench/hc/hc_site_k.cuh`, `mksitek.py`, `mksiteb.py`, `siteb.sh`, 2026-12-30)
- **1024 threads** (a thread holds 8 instead of 16 weights, 64 registers, 32 warps per SMX on the K40m): outputs agree to 8e-8, but slower everywhere. us per site, cold, both cards:

| | 2 tokens | 3 tokens | 4 tokens |
|---|---|---|---|
| production (512 threads) | **56.5** | **66.7** | **77.8** |
| 1024 threads, 2 rows per step, 1 block per SMX (K40m) and 2 (K40c) | 64.8 | 75.1 | 96.0 (spills) |
| 1024 threads, 4 rows per step | 62.7 | 72.4 | 94.5 (spills) |

  Likely reason: 8-byte instead of 16-byte loads, so twice as many loads for the same weights.
- **One PRMT per weight without the FADD** (float 32768 + u, the offset 32896*sum(x) once per row; 13 instead of 17 instructions per 4 weights with 2 tokens): 56.0 -> 55.3 us with 2 tokens, 66.7 -> 69.8 with 3.
  The site reads 4.5 MB of weights, 23 us at the measured 193 GB/s: the loops of the dense q8 kernels wait for memory more than for arithmetic. Closed.
- Less code in `hc_site<2,2,true>`: cold minus warm is only ~2.5 us per site, so 40 sites could give at most ~0.1 ms per round. Not built.
- **Trap:** `__ldg` counts as constant memory. After an unrelated change `ptxas` moved the loads of `xn` above the grid-wide wait, and 28 of 30 blocks read old values. It looked like -3 us (-5 %).
  An empty `asm volatile` on the pointer does not help (it is gone in the PTX); an address that depends on a value written to shared memory after the wait does. The production kernel is not affected today
  (bit-identical to the three separate kernels), but **every change of `kepler_hc_site_q8r` needs the comparison of `siteb.sh` again.**

### C2-K40 speed gate: `Q4_0 b64` for the 24 IQ4_XS gate/up layers - GO without FWHT, no gain on prompts (2026-12-30)
- **Microbenchmark** (`bench/bench_q40b64.cu`, `bench/bench_c2grid.cu`; cold caches, 8 experts, checked against a CPU sum, error ~1e-6 except the LUT kernel, see below), us per launch, K40m / K40c:

| kernel | 2 tokens | 3 tokens |
|---|---|---|
| IQ4_XS, production `kx_glu<0,1,12>`, 64 blocks | 78.8 / 75.0 | 110.4 / 105.6 |
| IQ4_XS, 2 rows, 32 blocks | 76.5 / 73.9 | 103.7 / 99.4 |
| **`Q4_0 b64`, no FWHT**, 32 blocks | **58.1 / 57.5** | **79.9 / 77.2** |
| `Q4_0 b64`, `k_fwht` as its own launch before it, 32 blocks | 63.4 / 63.5 | 85.4 / 83.3 |
| `Q4_0 b64`, FWHT inside the GLU, 64 blocks | 72.4 / 67.8 | 98.5 / 92.0 |
| the same, 32 blocks | 66.8 / 64.0 | 89.1 / 84.5 |
| 8-entry LUT b64, no FWHT, best setting | 67.2 / 64.3 | 92.9 / 87.2 |

  - The estimate "FWHT fused into the load of x costs 0.3-0.5 us per layer" was wrong: every block of every expert repeats it (~350 instructions per lane against 256 weights of work). As one launch per layer it costs 5.4-7.2 us.
  - Scales of a row first, then the nibbles (16-byte loads) is 3-5 us faster than 136-byte blocks. Half of the weights through I2F, half through PRMT is the best mix.
  - The LUT kernel did not reproduce the CPU reference (not debugged, format not chosen): its times are for the instruction mix only.
- **Server, real weights** (`bench/q40b64-retype.cpp`: the IQ4_XS values rounded to `Q4_0 b64`, no GPTQ, relative squared error 0.0088 on top of IQ4_XS; kernels `bench/q40b64.diff`; `bench/ab274.sh`, one run each, 400k setup):

| | IQ4_XS | `Q4_0 b64` |
|---|---|---|
| ms per round, two drafts (1.39 / 1.38 drafted) | 24.8 (24.6-24.8 in five runs) | **24.1** |
| ms per round, one draft | 21.9 | **21.5** |
| `llama-bench` tg128, t/s | 56.75, 56.74 | 57.41, 57.54 (+1.3 %) |
| `llama-bench` pp4096, t/s | 475.3, 471.2 | 476.3, 473.4 (+0.35 %, noise) |

  - The texts differ (other weights), so t/s of the server depends on the acceptance; compare ms per round. At equal acceptance about +2 to +2.8 %.
  - **Prompts: the promised +4-7 % is not there.** The unpacking of the weights is not what the grouped GEMM waits for.
  - With FWHT ~0.3-0.4 ms per round would remain (est. from the microbenchmark): below the 0.5 ms gate.
- **Verdict:** GO for `Q4_0 b64` + GPTQ **without** FWHT, if its quality holds. That variant was never measured on Colab. The only pair with and without FWHT is the LUT: +8 % output error without FWHT.

### Closed: 32 blocks per expert and 2 rows for IQ4_XS (`bench/ab273.sh`, 2026-12-30)
- 1-6 us per launch faster in the microbenchmark (table above), same texts, but 83.46 / 83.37 against 83.41 / 83.33 / 83.14 t/s in the server: noise. Not integrated.

### Colab L4 Nightly Gate (2026-12-30, 6h 24m): `C2` (`FWHT-256 + Q4_0 b64` GPTQ **GO**), `C3` (parked), `C4` (**CLOSED**), `C1` (done)
- Archive `kepler_night_2026-12-30.zip` (`Mix-33G`, KLD/dNLL x10^-3, noise = 268 flipped LSBs).
- **Task 2 (`C2-Gate`, `gate/up` layers 16-23 vs F16 ref, 64 docs, delta vs `IQ4_XS`, negative = better):**
  - `IQ4_XS` baseline: frozen median `0.616` / trimmed `3.10`; free `2.386` / `19.94`.
  - **`FWHT-256 + Q4_0 b64` (GPTQ, `4.25 bpw` = `0 B` extra VRAM, Kepler `1 PRMT/wt` `0 I2F`):** frozen **`0.515 / 2.66`** (`-0.101 ± 0.019`, `-0.44 ± 0.06`, dNLL `-4.7 ± 1.9`); free **`2.192 / 19.01`** (`-0.194 ± 0.045`, `-0.94 ± 0.31`, **dNLL `-6.2 ± 2.7`**) -> **GO** (strictly better quality than `IQ4_XS` via pure GPTQ; QAT adds `< 1 %`, not needed).
  - `FWHT-256 + Q4_0 b128`: frozen `0.571 / 2.98` (`-0.045 / -0.12`), free `2.312 / 19.74` (`-0.073 / -0.20`, ties `IQ4_XS` within noise).
  - `LUT b64` / `FWHT+LUT b64` (universal symmetric 8-entry table `12 38 63 90 120 153 195 255`): free `2.145 / 18.39` and `2.062 / 17.97` — best KLD, but non-linear LUT needs `PRMT + I2F` or `2 PRMT + FADD + LOP.XOR` on Kepler (slower than `Q4_0 b64`).
  - **`down` layers 32-39 (`Q5_K` = `0.137 / 0.53` frozen):** `FWHT+Q4_0 b64` `0.310 / 1.38`, `FWHT+LUT` `0.276 / 1.23`, `LUT` `0.330 / 1.45` (~2x worse) -> **CLOSED**.
- **Task 1 (`C3-Gate`, 80 HC sites, 48 docs):** weighted energy passes >= 95 % (`r=160` median `99.40 %`, mean-centered `95.8 %`); K40 needs `r`-unit pruning (not SVD, due to SiLU). Zero-shot `r=160` KLD `5.56 / 33.6` frozen (`13.3 / 106.4` free) vs noise `0.21 / 1.07` (`3.29 / 41.5`). Per-site local training (`44k` inputs, 600 steps) plateaus after 150 steps at `4.07 / 25.2` frozen (`11.2 / 94.2` free, only `-27..30 %`) -> unusable without full end-to-end PyTorch KL distillation, **parked behind C2**.
- **Task 3 (`C4-Gate`, `|SiLU(gate)*up|` zeroing, 40 layers):** 20 % gives frozen mean `4.60` (`0.33 / 1.71`), but JSON exceeds gate (`5.25` trimmed, `13.9` mean), and 20 % unstructured sparsity cannot speed up Kepler -> **CLOSED**.
- **Task 4 (`C1`, `imatrix_kepler.gguf`):** Unsloth `47db5944…` unchanged; custom `609k`-tok multi-domain `imatrix_kepler.gguf` (`389,231,776 B`, SHA-256 `c16d4f055f03910f76322527794587039301ceac2d84d9bcc023a26856dc58f8`; `.stats` NaN in 23 aux tensors) matches current `IQ4_XS` (`Δ trimmed KLD -0.03 ± 0.02` frozen, `-0.11 ± 0.19` free) -> **DONE**, no re-quant needed.

### 0158 (2026-12-30) & Full Production Test (`0001-0158` deployed): `ggml-backend-meta` relink after `stc_compute` eviction
- **Bug isolated by `fulltest.sh` `cancel.py` on `0157` (`16/17`, `texts part at char 26`):** `KG_DCACHE_KEEP=0` passed (`texts equal`), `KG_DCACHE_KEEP=1` + `GGML_CUDA_DISABLE_GRAPHS=1` still parted at char 26 (not CUDA graphs). Root cause in `ggml/src/ggml-backend-meta.cpp`: after `> 16` prefill graph reallocs (`N_STC_SLOTS = 16`, `24` reallocs on `cancel.py`'s 30k prompt), `stc_compute` LRU evicted shared KV/indexer/recurrent view slots while `decode_cache`'s private compute buffer survived; on `needs_rebuild`, existing compute `t_ij` skipped `init_tensor` so **`506` `t_ij->src[s]` / `t_ij->view_src` pointers remained dangling into recycled prefill slots** (also slowing `cancel.py` `run(False)` from `84.4` to `78.0 t/s`).
- **Fix (`patches/0158-ggml-meta-relink-surviving-simple-tensors-after-stc_.patch`):** during `needs_rebuild`, re-initialize missing meta `simple_tensors` bottom-up (`view_src` & `src` before consumer) into the buffer's clean next compute slot, then relink `t_ij->src[s]` and `t_ij->view_src` (`data`/`buffer`) across all surviving `leafs` and `nodes`.
  - `cancel.py` (30k, 2/3 aborts, `KG_DCACHE_KEEP=1`): **`texts equal`** (`127/152` drafts on both `run(True)` `86.7 t/s` and `run(False)` **`84.4 t/s`** vs `82.4 t/s` with `KG_DCACHE_KEEP=0`).
- **Full production test (`BIG=2 NMAX=2 CTV=q4_0 SLOT_MIB=250 MMTIER=1 bench/fulltest.sh` on `0158` `e498ef3`, `31m24s`) — 17/17 PASS:**
  - `pp4096`: `469.32 t/s` (`>= 455`)
  - **`decode (head_test)`:** **`82.41 t/s`** (`>= 73`; vs `77.28` in `0151`, **`+5.13 t/s` / `+6.64 %`** lossless!)
  - `repeated prompts`: `13/13`
  - **`turn of 15 new tokens`:** **`271 ms`** (`<= 350`; vs `294 ms` in `0151`, `-23 ms`)
  - `long prompt (380k)`: `374 t/s`, `needle 1/1`, `decode after it 64.7 t/s` (`68.57 t/s` steady warm)
  - `restored checkpoints`: `1/1`; **`aborted prompts (cancel.py)`:** **`1/1`**; `logprobs`: `1/1`; `varied`: `40/40`; `edits slowest`: `106.40 t/s`; `images`: `30/30`
  - `errors`: `0`, `server still running`: `1`, `peak VRAM`: **`12074 MiB`** (`<= 12150`), `hottest card`: **`76 C`** (`<= 78`).
- **Live `:8080` production verification (`0158`, `400k`, `-ctv q4_0`, `KG_MMPROJ_TIER=1`, `SLOT_MIB=250`):**
  - Startup `/health` in `63 s`, idle VRAM **`11509 / 11509 MiB`**, RAM avail **`10161 MiB`**.
  - `512x384` PNG image: **`1.84 s` prompt (`2.80 s` total wall)**, `71.5 t/s`; post-load VRAM **`11933 / 11839 MiB`**, RAM avail **`9153 MiB`**, temps `61 / 60 C`, `0` server errors.

### 0157 (A55, 2026-12-30): Keep per-`n_tokens` `decode_cache` across prefill ubatches (`src/llama-context.cpp`)
- `0067` (`8f3cfd4`) fixed both the `ggml-backend-meta.cpp` `stc_compute` slot-aliasing bug AND added a belt-and-suspenders `reset_decode_cache(false)` on every prefill ubatch (`ubatch.n_tokens > DECODE_CACHE_MAX`), forcing every request/turn to rebuild & re-capture its decode graphs (~100–120 ms overhead). Audit of `llm_graph_params::allow_reuse()`, `llm_graph_input_mem_hybrid::can_reuse()`, `llm_graph_input_qwen4exp_idx::can_reuse()`, and `llm_graph_input_qwen4exp_ple::can_reuse()` confirmed every shape/memory/KV-step/head/rs field is checked (while `memory_update` & `sched_reserve` still call `reset_decode_cache`).
- Gated behind `KG_DCACHE_KEEP=1` (default ON, `0` disables).
- **Alternating A/B (`keep0_a / keep1_a / keep1_b / keep0_b` on `0156`, 16/16 + 3/3 repeated SAM `T=4` code edit hashes 100 % bit-exact!):**
  - `head_test` (6p, 256 tok): `78.99 / 79.27` (mean **`79.13`**) -> **`81.49 / 81.54 t/s` (mean `81.52`, `+2.39 t/s` / `+3.02 %`, `25.45 -> 24.7 ms/r`, 6/6 faster!)**
  - `10x64-tok` short requests / tool calls: `78.57 / 80.41 t/s` (`1130.1 / 1110.3 ms/req`) -> **`89.21 / 89.34 t/s` (`1007.1 / 1004.5 ms/req`, `+9.79 t/s` / `+12.3 %`, `-114 ms/req`!)**
  - Repeated code edit (`SAM T=4`, exact `0067` regression case): 3/3 identical hash `a3cc84c0`, `r1 80.47 -> r2 103.29 / r3 102.82 t/s`.

### Closed by 405k hardware measurement (2026-12-30): A46 (HISA / Canopy / Twindex QSA indexer) & A47 (ECHO prefetch)
- Measured on real **404,750-token** QSA keys (`101,189` pools across all 10 QSA layers, `/tmp/qsa_405k.bin`) and live `KT_STAT` / `slotsim_a47` (`850` steady decode calls at `62,144` hot slots/layer, `0152` `WA + parV + umulhi + sink/freq`):
  - **A47 (`kt_fill` cold-miss cost at 405k):** `nq=2` `369.4 misses/layer`, `fill_us = 50.1 us/layer` (`0.50 ms/round`), `attn_us = 99.4 us/layer` (`0.99 ms/round`); `nq=3` `545.4 misses/layer`, `fill_us = 60.0 us/layer` (`0.60 ms/round`), `attn_us = 120.6 us/layer` (`1.21 ms/round`); **all steady mean `fill_us = 55.0 us/layer` (`0.55 ms/round`)**. `slotsim_a47` (`W=62,144`) confirmed `0152`'s `2-bit (age>>freq) + sink pin` eliminates all 48 sink evictions while matching/beating 4-way LRU (`463.3` vs `463.4` misses/call; freq-first `467.6` and 3-bit `465.3` both worse). With total `kt_fill` at only `0.55 ms/round`, ECHO prefetch cannot reach the `>= 0.4 ms/r` gate -> **CLOSED**.
  - **A46 (`eval_a46.cpp` on 101,189 real 405k pools across 10 layers, top-512 recall):**
    - `HISA B=16 mean` (top-512 sp = 8k pools): **`84.86 %`** (top-1024 sp = 16k pools: **`93.89 %`**); `HISA B=8` (top-1024 sp = 8k pools): **`90.62 %`** -> fails `>= 99.5 %` gate (RoPE breaks spatial key locality).
    - `Canopy [min, max]` exact lossless UB (`B=16` & `B=8`): **`100.00 %` of super-pools survive** on every layer (`0.00 %` pruned!) -> **CLOSED**.
    - `1-bit sign sketch`: `71.99 %` (`@4k`) / `86.25 %` (`@8k`).
    - `2-bit Lloyd sketch`: `97.09 %` (`@4k`) / **`99.71 %`** (`@8k`, `99.2–100.0 %` per layer) — still lossy (~1.5/512 misses/layer) and costs `+36 MiB/card` VRAM for at most `~0.4–0.6 ms/r` post-`0149` -> not lossless, **CLOSED** for Section A.

### 0155 (A52) & 0156 (A54) (2026-12-30): `k_qsa_merge` 6x PCIe reduction (`top-k.cu`) & short deep-chat turn chunking (`kepler-kvtier.cu`)
- **0155 (A52, `top-k.cu`, all kernels `STACK:0 LOCAL:0`):** packs `{col, val}` into 8B `uint2` (`ld.global.cv.v2.u32`), mirrors each card's own half in `80 KiB` local VRAM so `k_qsa_merge` reads ONLY peer's half over PCIe (6x fewer PCIe read txns), and folds `k_qsa_sync` into `k_qsa_merge` (`-10` launches/round; `ctr_dev[0]` advanced once in `k_mb_sample` `row==0 && tid==0`).
  - Standalone 2-GPU `bench_a52_2gpu`: `T=2` `16.60 ->` **`8.92 us/layer`** (`1.86x`), `T=3` `18.85 ->` **`9.52 us/layer`** (`1.98x`).
- **0156 (A54, `kepler-kvtier.cu`, `KG_KT_CHUNK_MAX=64`, `KG_KT_CHUNK_MIN_KV=8192`, `0` disables):** processes short user turns / tool calls (`5 <= nq <= 64` at `n_kv >= 8192`) in 4-query slices through `kt_lookup` + `kt_fill` + `kepler_qsa_dec`, avoiding `kt_forget` and the ~1.6 GB full-layer PCIe copy at 400k while keeping the 62k-slot hot VRAM table warm.
- **92k deep-chat turns (`run_a52_a54_100k.py`):** `A54` cut prompt latency by **`-58 to -72 ms`** (`warm 459 -> 394 ms`, `26 tok 503 -> 431 ms`, `44 tok 609 -> 551 ms`, `57 tok 656 -> 598 ms`, `36 tok 557 -> 491 ms`) and kept the hot table warm (`44 tok` 64-tok decode **`64.3 -> 71.7 t/s`**, `-167 ms` wall).
- **405k deep-chat alternating A/B (`run_360k_suite.py`, `404,750`-tok disk cache reloaded in `11 s`, `base_a / a52_only / a52_a54 / base_b`, `-c 409600 -ctk q8_0 -ctv q4_0`, `NMAX=2`, `headA1`, `SLOT_MIB=250`):**
  - `base_a` / `base_b` (`0154` baseline): `warm (19 tok)` `1172 / 1356 ms`, `t1 (27 tok)` `799 / 807 ms`, `t3 (57 tok)` `973 / 971 ms` (`62.4 / 58.7 t/s`), `steady (36 tok + 256 gen)` prompt `855 / 857 ms`, decode **`65.15 / 67.53 t/s` (mean `66.34 t/s`)**.
  - **`a52_only` (`0155`):** `steady` decode **`67.98 t/s`** (`+1.64 t/s` vs baseline mean), `t2` `63.7`, `t3` `63.3 t/s`.
  - **`a52_a54` (`0155 + 0156`):** `warm` **`943 ms` (`-321 ms`)**, `t1` **`525 ms` (`-278 ms`, `-34.6 %`)**, `t3` **`764 ms` (`-208 ms`) + `68.0 t/s` warm decode (`+7.5 t/s`)**, `steady` prompt **`583 ms` (`-273 ms`, `-31.9 %`) + `68.57 t/s` decode (`-458 ms` wall vs `base_a`)**.

### 0154 (A51, 2026-12-30): Vectorized persistent `PRMT` `Q6_K` rescore for target & draft `lm_head` sketches (`kepler-gemv.cu`)
- Replaced scalar `I2F` `kgs2_rescore` (`5,760` blocks at `NC=3`, re-reading `x` 1,920x/token) and draft `kgs_rescore` (`240` blocks) with persistent warp-per-row `kgs2_rescore_st<4,3>` (`45` blocks x `4` warps, `REG:159 STACK:0 LOCAL:0`, `SHARED:6720`, 8-byte smem banks, reusing exact `kg_q6_sdec` `PRMT` decoder, double-buffered `uint4 __ldg` row prefetch, `KG_TSK_FAST=1` default ON, `0` disables; also adds opt-in `KG_TSK_GLOB` global top-K via `kgs2_global_topk` `REG:25 STACK:0`, default `0` = exact same 1,920 candidates).
- **Microbench (`bench_a51`, K40m / K40c, exact `ncand=1920`, `diff=2.4-2.8e-4`):**
  - `NC=1`: `155.5 / 151.0` -> **`35.7 / 35.5 us`** (`-119.8 / -115.5 us`, `4.3x`)
  - `NC=2`: `303.3 / 294.6` -> **`63.5 / 49.6 us`** (`-239.8 / -245.1 us`, `4.8–5.9x`)
  - `NC=3`: `451.2 / 438.1` -> **`92.1 / 71.3 us`** (`-359.1 / -366.8 us`, `4.9–6.1x`)
- **Alternating E2E A/B (`0154` vs `0153`, `11838 MiB` both, 18/18 100 % identical hashes across `head_test`, `T=0`, `T=0.7`):**
  - `head_test` (6p): `base_a 78.27` / `base_b 78.48` -> **`fast_1920 79.19 t/s`** (`+0.81 t/s` / `+1.04 %`, `25.7 -> 25.4 ms/r`, 6/6 faster); `fast_512 79.26 t/s`.
  - `T=0` (12p mean): `base_a 84.67` / `base_b 84.64` -> **`fast_1920 85.39 t/s`** (`+0.73 t/s`, 11/12 faster); `fast_512 85.57 t/s` (`+0.91 t/s`, 12/12 faster).
  - `T=0.7` (6p mean): `base_a 79.42` / `base_b 78.97` -> **`fast_1920 79.76 t/s`** (`+0.56 t/s`, 6/6 faster); `fast_512 79.63 t/s`.
  - Because `fast_1920` captures ~95 % of `fast_512` with zero candidate change (`Mean PPL 4.2676` on `mix2k.txt` vs `4.2725` in `0130`), `KG_TSK_GLOB=0` stays the lossless default.

### 0153 (A48, 2026-12-30): Post-draft2 abort-to-T2 gate (`common/speculative.cpp`)
- Offline simulation (`sim_a48.py`) on `10,756` live `0151` rounds (`6,619` @ `T=0`, `4,137` @ `T=0.7`, `headA1`, `CTV=q4_0`) showed `adapt=0.60/0.50 + evict_p2=0.55` matched online logistic `LogEVICT` within `0.07 %` (`+0.67 %` @ `T=0`, `+0.80 %` @ `T=0.7`).
- Because the 2nd draft step costs only `~1.7 ms` while a 3-token verify costs `~5.0 ms` more than a 2-token verify, lowering `adapt`/`adapt_down` from `0.70/0.60` to `0.60/0.50` and aborting the 2nd draft BEFORE `common_sampler_accept` & `result.push_back` whenever `p2 < 0.55` (`KG_MTP_EVICT_P2=0.55`, `0` disables) filters low-probability 2nd drafts without polluting sampler state (`server-context.cpp` already trims `ctx_dft` back to `ckpt.pos_max + 1`).
- **Live A/B (`0152 + 0153` vs `0151`, `11838 MiB` both, 100 % deterministic across 2 runs — 6/6 identical hashes):**
  - `head_test` (6p): `77.38/77.37` -> **`78.27 / 78.25 t/s`** (`+0.88 t/s` / `+1.14 %`, `acc 74.5 %` vs `72.6 %`, `2.01` vs `1.94 tok/r`)
  - `T=0` (12p mean): `82.69/82.63` -> **`84.25 t/s`** (`+1.59 t/s` / `+1.92 %`; `json +3.2`, `code-th +3.0`, `math-th +3.3`, `prose-ru +2.6`, `prose-en +2.2`)
  - `T=0.7` (6p mean): `77.69/77.78` -> **`78.59 t/s`** (`+0.86 t/s` / `+1.10 %`; `prose-ru +1.4`, `prose-en-th +2.5`, `prose-ru-th +1.6`, `code +0.7`)

### 0152 (A50, 2026-12-30): Kepler KV-tier write-allocate, parallel K+V fill, `__umulhi` set mod, sink+freq eviction (`kepler-kvtier.cu`)
- Four lossless optimizations in `kepler-kvtier.cu` (0 extra VRAM, all 15 kernels `STACK:0 LOCAL:0`):
  1. **Decode write-allocate (`kt_store_wa`, `n <= 4`, `KG_KT_WA=1`):** writes new K/V directly to both pinned host RAM and the hot VRAM table in one pass (order-independent between K and V), eliminating 10 `kt_void` launches and 20–30 guaranteed PCIe round-trip cache misses per round on newly generated tokens.
  2. **Parallel K+V warp load (`kt_fill<144>`, `KG_KT_PARV=1`):** splits each 32-lane warp into `0..16` (K, `272 B`) and `17..25` (V `q4_0`, `144 B`) so K and V cross PCIe concurrently (`2x` MLP per miss; regs drop `37 -> 32`).
  3. **`__umulhi` reciprocal (`kt_mod`):** replaces runtime `% n_set` (~20-instr emulated division, ~61.5k times/round) with Granlund-Montgomery `__umulhi` (verified exact on `[0, 500000]` at init).
  4. **Attention-sink protection (`c < 64`) + 2-bit saturating frequency (`KG_KT_FREQ=1`):** packed in the top 2 bits of `use[]` (`0 B` extra VRAM).
- **Alternating A/B** (`base_a / a50_only / base_b`, `-c 409600 -ctk q8_0 -ctv q4_0`, `NMAX=2`, head `A1`, `KG_MTP_SKETCH=1`, `KG_KV_HOST=1 KG_KV_SLOT_MIB=250`, `11838 MiB` per card both):
  - `head_test` (6p): `base_a 77.38` / `base_b 77.37` -> **`77.73 t/s` (`+0.35 t/s`, 6/6 faster, 100 % identical hashes)**
  - `T=0` (12p mean): `base_a 82.69` / `base_b 82.63` -> **`82.85 t/s` (`+0.19 t/s`, 10/12 faster, 100 % identical hashes)**
  - `T=0.7` (6p mean): `base_a 77.69` / `base_b 77.78` -> **`78.04 t/s` (`+0.30 t/s`, 6/6 faster, 100 % identical hashes)**

### Closed by hardware microbench (2026-12-30): A49 `0x4B000000` for `Q4_K`/`Q5_K` MoE experts & 8-byte smem banks (`bench_a49_fast.cu`)
- Code & SASS audit of `0107` (`kx_glu<1,2,12>`, `kx_down<1,2,4,4>`, `kx_down<2,2,4,6>`) showed all 32 `Q4_K`/`Q5_K` weights already use `KG_NIB2F` (`PRMT` `0.5 + q/256`, 0 `I2F`), leaving only the 4 scales/mins on `I2F` (`I2F=18 / PRMT=140` in `kx_glu`, `I2F=10 / PRMT=70` in `kx_down`).
- Cold-I-cache + cold-L2 microbench on K40m / K40c (`NT=2` & `NT=3`, 0 spills):
  - **`Q4_K GLU` (16 layers):** `0x4B000000` scales (0 `I2F`) **slowed K40m by `+4.10 us` (`+6.1 %`, `67.60 -> 71.70 us`) at `NT=2` and `+5.92 us` (`+6.2 %`, `96.06 -> 101.98 us`) at `NT=3`** because `PRMT` is already saturated while `I2F` runs in parallel; hybrid `2x4B+2xI2F` saved only `0.60 / 1.30 us` (`0.010-0.021 ms/r`); 8-byte smem banks neutral (`-0.18 / -0.15 us` K40m, `+0.29 / -0.11 us` K40c).
  - **`Q4_K down` (32 layers) & `Q5_K down` (8 layers):** `0x4B000000` gave `-0.88 / -0.06 us` (`Q4_K`) and `-0.76 / -1.56 us` (`Q5_K`) on K40m, `+0.17 / +0.44 us` slower on K40c at `NT=2`.
  - Pure `0x4B000000` is net **slower** on K40m (`+0.03..+0.08 ms/r`); best cherry-picked hybrid saves `<= 0.03-0.05 ms/r` (far below the `0.15 ms/r` gate) -> **CLOSED**.

### Hardware check: single Tesla K80 (`2x GK210`, `cc 3.7`, 24 GiB) vs 2x Tesla K40 (`0149`, 2026-12-29)
- Single Tesla K80 (`13 SMX/chip`, `128K regs`, `112 KiB smem`, `0` retired pages, `875 / 2505 MHz`, `ECC OFF` -> `12206 MiB x 2`, `PIX` hardware P2P over PLX PEX8747 `Gen3 x16`: `7.98 GB/s` 64 MB copy, `7.91 us` 8 KB copy).
- **36-bit Ivy Bridge (64 GiB physical) addressing limit:** K80's two 16 GiB BAR1s behind the PLX bridge require a `48.0 GiB` (`0xc00000000`) aligned bridge window in Linux, leaving `0 B` above `0x400000000` (required `mem=16G` to trim the top `512 MiB` of RAM at `0x400000000..0x41fffffff`). This also makes **`K80 + K40` (`48 + 16 = 64 GiB` + RAM > `64 GiB`) physically unmappable** on 36-bit Xeon E3 v2.
- Raw GDDR5 bandwidth (`__ldg float4`, ECC OFF, `875/2505 MHz`): **`193.65 / 193.63 GB/s`** (74.5 % of K40's `260 GB/s`).
- `0149` (`-c 409600`, `NMAX=2`, head A1, stock `149 W` PL): `pp512` **`254.92 t/s`** (power-capped at 149 W + GPU0 thermal throttling), `head_test p1` **`69.31 t/s`** (`14.43 ms/tok`, `11829 MiB`, 836 MHz PL-capped) vs **`83.08 t/s`** on 2xK40 (`-16.6 %`). Note: this K80 unit had a `32 C` GPU0-vs-GPU1 delta (`83 C` vs `51 C` at `145 W` / 100 % fan -> dried paste on GPU0), triggering `gpu-watchdog` at 82 C. Verdict: **2x Tesla K40 stays clearly faster** (`+15-20 %` decode, `+40-50 %` prefill).

### Neutral: fewer small launches around the QSA attention (`bench/qsa-glue.diff`, 2026-12-22)
- Gate read as a strided view instead of a copy (-10 launches per round and card): same texts, 66.86 vs 66.76 t/s, noise.
- The two constant fills of each QSA layer shared by all layers (-18 launches): 26.5 vs 26.5 ms per round, and 3 of 6 texts change
  at n-max 1 (reproducible; none at n-max 2). Cause not found: either the other memory layout selects other fusions, or a kernel
  touches memory outside of its tensors. Not integrated, listed in TOTEST.
- **Lesson:** small launches cost next to nothing in the replayed graph. The gathers of 0077 paid because of their 7 us each.

### Card balance and what is left in a round (profile of 0076 / 0077, n-max 1, 2026-12-22)
- Kernel time between two AllReduces, K40m / K40c, us (launch order from `KPROF_SEQ`, mean time per kernel; sums of the nine largest
  kernels where the tail of the round falls into the same bucket): GDN segment 237 / 233, attention 364 / 361, MoE with Q4_K
  experts ~268 / ~265, MoE with IQ4_XS ~287 / ~273.
- **An uneven split could save at most ~0.2 ms per round (< 0.7 %)**, only in the 24 IQ4_XS layers, and nothing there with Q4_K
  experts. Not built (`ffn_down_exps`, K = 512, does not allow it anyway).
- The segments (~22 ms), 80 AllReduces with hc_post + norm (~3 ms) and the draft pass (~1.8 ms) add up to the whole round of
  26.6 ms: no idle time to collect. What is left is time inside the kernels: dense q8r ~10 ms, experts ~6 ms, AllReduce ~3 ms,
  hc_pre 1.7, GDN 1.5, router 1.2.

### Decode at depth (0074, llama-bench tg128, MTP off, r = 2, 2026-12-22)
- d0 51.41, d4096 50.33 (-2.1 %), d8192 49.76 (-3.2 %), d16384 48.38 (-5.9 %) t/s, +-0.1-0.7.
- `bench/prof_depth.sh`, d0 -> d16384 per token: TOP_K +0.5 ms on both cards, QSA attention +0.48 / +0.39 ms, mask to index list
  about +0.27 ms. The profile subtracts two runs with an 80 s prefill, so prefill kernels leave noise of several ms; the last
  one may be part of it. The parts add up to the measured 1.2 ms per token. Nothing to gain at normal chat length.

**Fastest config now (2026-12-22, 0081): server MTP n-max 1 70.3 t/s** (6-prompt mean, `bench/head_test.py`), 71.0 with Q4_K experts
(24 prompts, `bench/head_test2.py`). 0073: 66.2 t/s (6-prompt mean, `bench/head_test.py`). Before that:

**Fastest config now (2026-12-18, patches up to 0070):** `-sm tensor -ts 50/50 -fa 1`, MTP `n-max 1`, `KG_MTP_SKETCH=1`, `KG_MTP_SAM=1`, `KG_QSA_KPOOL_FUSE=1`, `KG_Q8R_MULTI=1` (all default ON), K40m CPU x16 + K40c CPU x4: **`llama-server` MTP + SAM up to 75.63+ t/s (peak `tg_3s = 85.15 t/s`!) on code editing** and **~61.7–62.1 t/s** on fresh chat prompts (p3 **63.1–63.4**), **`llama-server` plain (no MTP) 53.71 t/s** (peak **53.85**), **CLI MTP `p2` 64.22 t/s** / `p1` **60.69 t/s**, **`llama-bench tg128 @ d0` 50.26 t/s** (>50 t/s!), **`pp4` 100.27 t/s** (`39.89 ms`, >100 t/s!), **`@ d8192` 47.42–47.82**, **`@ d16384` 45.11**, pp512 ~250. Earlier: 0069 tg128 49.61 / plain server 53.21 / MTP 62.07; 0068 server MTP 61.12 / plain 51.99; 0065 61.3 / 51.11; 0064 60.76 / 50.78; 0063 60.24; 0062 59.14 / 50.16; 0061 56.82; 0060 54.94 / 46.37; layer split started at 35.1.
