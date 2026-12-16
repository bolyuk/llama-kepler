# llama-kepler in one page (state 2026-12-16, patches 0001-0047)

Compact context for reviewers with a small context window. Full numbers: RESULTS.md, open items: PLAN.md.

## Setup
- Host: Celeron G1610 (2 cores, no AVX), **3.8 GB DDR3**, PCIe 2.0. NVIDIA driver 470, CUDA 11.8.
  nvprof / Nsight metrics do not work on this rig; own profiler `bench/kprof3.cpp` (per-kernel GPU time, LD_PRELOAD).
- GPUs: K40m (GK110B, cc 3.5) on CPU root port x16 = CUDA0; K40c (GK180, cc 3.7: 2x registers, 112 KB smem/SM) on
  CPU root port 00:06.0 x4 = CUDA1. **No P2P** (`cudaDeviceCanAccessPeer` = 0; registering the peer BAR as IoMemory
  is refused on driver 470). ECC off, 875 MHz.
- Model: Qwen4-35B-A3B abliterated GGUF (33.1 GB, 56.4B params incl. the n-gram embedding). Attention/GDN/hc q8_0,
  experts iq4_xs/q4_K/q5_K, lm_head q6_K. 40 layers (30 Gated DeltaNet + 10 attention), 4-stream hyper-connections
  (hc_pre / hc_post), 256 experts top-8 + 1 shared, expert GEMV K=2048 N=512, MTP head = 1 layer (nextn).
  `per_layer_token_embd` (n-gram embedding, ~20B params) is kept on the CPU, read from the mmap (does not fit VRAM).
- Run: `-sm tensor -ts 50/50 -ngl 99 -fa 1 -ot per_layer_token_embd=CPU`, `GGML_CUDA_GRAPHS_PRE_VOLTA=1`
  (CUDA graphs on Kepler), MTP `--spec-type draft-mtp --spec-draft-n-max 1`, `KG_MTP_SKETCH=1`.

## Numbers
| | start (2026-12-15) | now |
|---|---|---|
| llama-bench tg128 (depth 0) | 29.2 | 44.3-44.5 (45.0 with opt-in 0047) |
| CLI MTP, temp 0, 256 tok | net loss (25-27) | **50.0-50.1**, acceptance 82 % |
| pp512 | 143 | ~250 |
| server, real chats | 28 | 47-49 short context, 41-42 at 2-32k (plateau), 75-89 % acceptance |
Per token per card (~22.5 ms): big GEMVs ~11 ms (at the Kepler limit for these formats), mirrored small ops ~4-5 ms,
AllReduce 80 x ~18 us ~1.4 ms (now inside the CUDA graph, fused with the next op), host gap ~1-2 ms.
Noise: tg moves +-1.5 t/s with the page cache (3.8 GB RAM vs the mmap'd n-gram table); only alternating A/Bs compare.

## What made the difference (patch -> effect)
- Own Kepler GEMVs (q4_K/q5_K/iq4_xs/q6_K) + q8_0 repacked per row (q8r, 0029): 29 -> 35 t/s.
- Tensor split with the in-kernel AllReduce enabled on Kepler (0034, spin without `__nanosleep`), meta-backend fusions
  (0035), CPU sampling prefilter (0036), MTP catch-up merge (0037): ~41.5 plain / 46.5 MTP.
- Layer-glue fusions: hc_post+norm (0040), sketch lm_head for the MTP draft (0041), GDN tail (0042), MoE tail into the
  shexp gate (0045), **deferred AllReduce fused with hc_post+norm, token in device memory so graphs replay (0046)**.
- K40c moved from the PCH x4 to a CPU x4 root port: +4.4 % tg.

## Tried and negative (do not re-suggest without a new angle)
- Union / dedup of experts in the 2-token verify: 2 tokens share only 3-4 of 8 experts; dedup kernels -3 % (x traffic).
- Fewer experts (7: KLD 0.116), F16/BF16 AllReduce wire (KLD 0.025), requantizing q8_0 dense to K-quants (slower:
  integer unpack costs ~3x the FMAs on Kepler: PRMT 87, LOP 85, SHR 64 vs FFMA 168 ops/clk/SM).
- AllReduce: P2P writes (impossible), CPU relay (17.8 vs 16.3 us), GDRCopy, wider vectors / more blocks (no change).
  Copy engines only help large (prefill) tensors; decode ARs are 8 KB and latency-bound.
- MoE GEMV rewrites in CUDA C (precomputed sums, double-buffered loads, x in registers): +-3 %, K40m spills at 64 regs.
- SASS control-word patching (KeplerAs + own ELF patcher): +22-27 % on synthetic int/FFMA mixes, 0 end-to-end.
- ptxas 10.2 (-1.2 %), sm_35+37 fat build, MoE on two streams, router+top-k fusion, uneven lm_head split, ngram-mod
  and DFlash2 drafters (acceptance too low on the abliterated target; 3-4 token verify costs 1.5-2x a 2-token pass).
- 0047 (MoE tail as the shexp down epilogue): tg +1.1 % but MTP -0.6..-1.3 %, opt-in only.

## Open (PLAN.md)
1. Long-context decode: profile at depth 2k-16k (server drops 47 -> 41 by ~2k, then flat).
2. MTP head version: card reportedly updated the MTP module 2026-12-07; our GGUF has no provenance -> graft newer nextn.
3. LL-style AllReduce (8-byte {value, token} words, one PCIe round trip instead of flag + data).
4. GEMV load-latency analysis in SASS (read-only kernel ~25 us vs full ~40 us -> gap exists), then hand scheduling.
5. Shexp gate as a 257th router row (makes 0047 cheap enough for MTP), per-device mmid threshold (prefill),
   L2 prefetch of the next GEMV during the AR spin, n-gram embedding page faults (RAM).
