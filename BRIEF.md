# llama-kepler in one page (state 2026-12-27, patches 0001-0144; production runs 0144 with 400k)

Compact context for reviewers with a small context window. Full numbers: RESULTS.md, open items: PLAN.md.

## Setup
- Host: Xeon E3-1220 v2 (4 cores, AVX + F16C, no AVX2 / FMA), 16 GB DDR3. NVIDIA driver 470, CUDA 11.8.
  nvprof / Nsight metrics do not work on this rig; own profiler `bench/kprof3.cpp` (per-kernel GPU time, LD_PRELOAD; it does not see cuBLAS).
- GPUs: K40m (GK110B, cc 3.5) on CPU root port 00:01.0, Gen3 x8 = CUDA0; K40c (cc 3.7: 2x registers, 112 KB smem/SM) on CPU root port
  00:01.1, Gen3 x8 = CUDA1 (Gen3 x16 and Gen2 x4 until 2026-12-23). **No P2P** (`cudaDeviceCanAccessPeer` = 0; registering the peer BAR as IoMemory is refused on driver 470).
  ECC off, 875 MHz.
- Model: Qwen4-35B-A3B abliterated GGUF (33.1 GB, 56.4B params incl. the n-gram embedding). Attention/GDN/hc q8_0,
  experts iq4_xs/q4_K/q5_K, lm_head q6_K. 40 layers (30 Gated DeltaNet + 10 sparse attention with an indexer, "QSA"), 4-stream
  hyper-connections (hc_pre / hc_post), 256 experts top-8 + 1 shared, expert GEMV K=2048 N=512, MTP head = 1 layer (nextn).
  `per_layer_token_embd` (n-gram embedding, ~20B params) is kept on the CPU, read from the mmap (does not fit VRAM).
- Run: `-sm tensor -ts 50/50 -ngl 99 -fa 1 -ot per_layer_token_embd=CPU`, `GGML_CUDA_GRAPHS_PRE_VOLTA=1` (CUDA graphs on Kepler), MTP
  `--spec-type draft-mtp --spec-draft-n-max 1`, `KG_MTP_SKETCH=1 KG_Q8R_EXACT=0`; long context `-c 102400 -ub 1024 --spec-draft-n-ubatch 256`
  with q8_0 K/V for model and draft.

## Numbers
| t/s | start (2026-12-15) | now |
|---|---|---|
| server, MTP, short context | 28 (without MTP) | 77.3 |
| server, MTP, code edits and copies (suffix drafts) | - | 106-115 |
| server, MTP, after a 98k prompt | - | 69-73 |
| prompts, 4k / a full 98k prompt, `-ub 1024` | 143 (pp512) | 473 / 453 |
| 15 new tokens in a chat, time to the answer | - | 0.28 s |
| back to an 86k chat with `--cache-disk` | - | 3 s (184 s without) |
| context | 32k | 102400 (12094 of 12206 MiB per card) |

All at 0136 with the stock head. 0137 adds a second draft for the retrained head A1: code, JSON, maths +4-9 %, prose about the same. A round with one draft takes 22.7 ms (2-token verify + draft, 1.76 tokens on average). On the K40m: hyper-connection sites with the exchange 6.9 ms, experts 5.0,
dense q8 5.4, delta net 1.9, sparse attention ~1.5, draft head 1.7, lm_head 0.8. Only alternating A/Bs compare.

## What made the difference (patch -> effect)
- Own Kepler GEMVs (q4_K/q5_K/iq4_xs/q6_K) + q8_0 repacked per row (q8r, 0029): 29 -> 35 t/s.
- Tensor split with the in-kernel AllReduce (0034), meta-backend fusions (0035), CPU sampling prefilter (0036), MTP catch-up merge (0037).
- Fusions: hc_post+norm (0040), sketch lm_head for the draft (0041), GDN tail (0042), MoE tail (0045), deferred AllReduce fused with
  hc_post+norm, token in device memory so graphs replay (0046), sibling GEMVs (0070), the whole hyper-connection site in one launch (0105), expert kernels with x in registers and fewer instructions (0107), addresses kept in registers and less waiting inside the site kernel (0108, 0109), launch settings measured with cold instruction caches (0081, 0089).
- Suffix-automaton drafts next to the MTP head (0068), gathers (0077), compact indexer cache (0082) and small K/V for 100k (0083-0088).
- Prefill: grouped expert GEMM (0014, 0044, 0090), int16 AllReduce wire (0092, +5.4 %), sparse attention (0093, +4.7 %) and indexer (0094, +1.9 %)
  with register tiles instead of shared memory, SGEMMs with the weight transposed (0099, +6.0 %).

## Tried and negative (do not re-suggest without a new angle)
- Union / dedup of experts in the 2-token verify: 2 tokens share only 3-4 of 8 experts; dedup kernels -3 % (x traffic).
- Fewer experts (7: KLD 0.116), F16/BF16 AllReduce wire (KLD 0.025), requantizing q8_0 dense to K-quants (slower:
  integer unpack costs ~3x the FMAs on Kepler: PRMT 87, LOP 85, SHR 64 vs FFMA 168 ops/clk/SM).
- Hot experts through cuBLAS, hyper-connection chain split between the cards, uneven split between the cards.
- AllReduce: P2P writes (impossible), CPU relay (17.8 vs 16.3 us), GDRCopy, wider vectors / more blocks (no change).
  Copy engines only help large (prefill) tensors; decode ARs are 8 KB and latency-bound.
- MoE GEMV: double-buffered loads, prefetching, texture or shared-memory tables, persistent blocks over all experts (0107 is what worked).
- SASS control-word patching (KeplerAs + own ELF patcher): +22-27 % on synthetic int/FFMA mixes, 0 end-to-end.
- ptxas 10.2 (-1.2 %), sm_35+37 fat build, MoE on two streams, router+top-k fusion, uneven lm_head split, ngram-mod
  and DFlash2 drafters (acceptance too low on the abliterated target; 3-4 token verify costs 1.5-2x a 2-token pass).
- 0047 (MoE tail as the shexp down epilogue) alone: tg +1.1 % but MTP -0.6..-1.3 %. Fixed in 0065 and on by default since then (`KG_MOE_TAIL_EPI=0` = off).
- Closed in December after 0109: a head trained for the first token (at or below the stock head), suffix tree over earlier answers (+0.1 %), skipping weak attention cells (there are none),
  one list of cells as a union, int8 / BF16 wire for decode, partial results written to host memory by the producer kernels, write-combined memory, `cublasGemmEx` (does not run on Kepler), a cubic instead of the iq4_xs codebook.

## Open (PLAN.md)
1. Two drafts per round: the third token became cheaper since the retrained heads v3 and A1 were rejected; measure them again (A34).
2. Context of 256k with K/V in RAM and VRAM as the cache (A15).
3. Core clock by VBIOS, est. +10-18 %, owner only.
4. Changes of the quality: 5-bit V cache, cheaper 4-bit codebook for the experts. Owner's word.
