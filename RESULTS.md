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

## Current state (patches 0001-0012), tg128 / pp512 t/s, K40c ECC off, app clocks 875 MHz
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
