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
Only q4_K tensors so far (q5_K/q6_K/q8_0 still on mmvq).

Quality, Qwen3.5-9B, llama-perplexity `-c 256 -ub 1 --chunks 6` (every token through the GEMV path), base = mmvq:
mean KLD 0.00045, 99.9% KLD 0.0098, same top-1 99.5%, PPL ratio 1.0006 ± 0.0012.
(Greedy text diverges after a few tokens: near-tie flips between q8_1-quantized x in mmvq and exact F32 x here.)
`test-backend-ops -o MUL_MAT -p type_a=q4_K`: all n=1 cases OK; run aborts later on a pre-existing Kepler gap
(no nc-converter for K-quants in the cuBLAS path, mm.cu `convert_func != nullptr`), see TODO.
