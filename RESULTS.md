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
