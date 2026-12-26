> Historical (state of patch 0041, 47 t/s). Not a list of open work. Outcome: A closed, B closed (all 8 experts matter), C closed (no P2P), D done (0090-0130), E done (0131, 0136), F partly done (0046), G open but changes the quality (PLAN),
> H used for 0105-0115, I closed, J done, K closed (2026-12-26), L done (Xeon, 16 GB).

# Research: what is left to try (2026-12-16)

Desk research on top of PLAN.md / RESULTS.md at patch 0041 (server MTP 47-49.6 t/s, tensor 50/50). No rig
measurements behind this file: every number is either from RESULTS.md, from a cited source, or marked as an estimate.
Items already in PLAN.md are only referenced, not repeated. Per-token budget per card (RESULTS, kprof3, ~24 ms):
big GEMVs ~11, mirrored small ops ~5, per-kernel overhead ~2.8 (overlaps), AllReduce ~2.2, host gap ~1.8 (~0.9 after 0036).

## 0. For the assistant, TTFT matters more than the last t/s
- 47 t/s is ~10x faster than speech; a first sentence (~15-20 tokens) is ~0.4 s. Prefill is ~190 t/s: a turn with
  ~1500 new tokens (RAG snippets + history) costs ~8 s before the first token. For the voice use case the levers are
  prefix caching (E) and prefill speed (D), not decode.
- MTP acceptance in RESULTS is measured at temp 0. Measure it at the assistant's real sampling settings before
  tuning around it (K).

## 1. New items (estimates are per-token t/s unless noted; "first step" uses tools that already exist)

### A. Deduplicate experts in the 2-3 token verify pass - est. +1.5-2.5 % MTP, makes n-max 2 cheaper
- RESULTS (0032) says "two tokens pick ~16 experts, not avoidable". The MoE-SD literature measures otherwise:
  consecutive tokens share experts far above independence. 2610.34440: layer-mean overlap rho(2) 0.363 (OLMoE),
  0.480 (Qwen3-30B-A3B), 0.492 (gpt-oss) vs 0.0625-0.125 uniform. 2610.38981: Qwen3-30B adjacent-position share
  0.431 (independence 0.119), 4-token union 19.5 experts vs 26.9 independent; fine-grained MoEs (k/N <= 1/16, ours is
  8/256) get a further 21-34 % reduction. A 2-token union of ~12-13 instead of 16 is the likely order for Qwen4.
- Our decode MUL_MAT_ID runs one channel per (token, slot) (`kepler-gemv.cu`, `channels = n_used * ntok`), so a shared
  expert is decoded twice. On bandwidth-bound GPUs dedup does not pay at 2 tokens (2610.34440: the dedup kernel is
  slower at n = 2 everywhere they measured, because the per-slot re-read hits L2). On Kepler the re-read cost is not the
  bytes but the integer unpack (RESULTS: PRMT/LOP/SHR ~3x the FFMA work), so the trade is different: one decode of
  the weights, two FFMAs per weight - the same reason the 2-column q6_K/q8r kernels pay.
- First step: dump the router ids of the verify passes (KG_DUMP-style env, like the GDN dump), count the per-layer
  union over EN/RU/code. Then a channel-per-unique-expert variant of the iq4_xs / q4_K / q5_K MoE GEMV with a
  per-channel column mask (x for both tokens in registers), microbenchmarked on real id traces (`bench/moe4k.cu`).
- Estimate: the second token adds ~2 ms of experts per card per pass; ~40 % overlap and a free dedup -> ~0.8 ms
  of a ~40 ms MTP step for 1.8 tokens. Larger for 3-token passes, where it moves the n-max 2 break-even (see section 2).

### B. Dynamic expert skipping (ik_llama "SER" rule) - 1-hour quality test, ceiling ~+3 %
- ik_llama.cpp PR 239: keep the top K_min experts, keep the rest only if p_i > t * p_top1 (`-ser Kmin,t`). Reported:
  DeepSeek-Lite K_min 4, t 0.4 -> +12 % TG on an RTX 4080 at ~1.6 % PPL error; CPU +5-7 % at K_min 4, t 0.2.
- RESULTS ruled out a fixed 7 experts (KLD 0.116). A relative threshold is different: tokens with flat routing keep
  all 8, only peaked ones lose their tail. Cheap to try because our MoE kernels already skip negative ids
  (`kg_channel` in `kepler-gemv.cu`: "returns false for a skipped expert (negative id)"): mask ids after top-k, renormalise or not.
- Gate: KLD vs 8 experts at t = 0.05 / 0.1 / 0.2 and the mean number of experts kept. Experts are ~2.5 of ~24 ms, so
  even 25 % fewer is ~+2.5 %; more inside verify passes. Expect it to fail the noise-floor gate on this model; worth
  one perplexity run to close it.

### C. AllReduce without reading over PCIe - est. +4-5 %, overlaps with the slot move
- **Done 2026-12-16: negative** (no IO-memory registration of GPU BARs on driver 470; CPU relay 17.8 vs 16.3 us, RESULTS.md).
- RESULTS (arbench): flags only 7.7 us, 2048 floats 21.3 us -> most of an AR is the peer GPU *reading* host memory
  (non-posted PCIe reads, latency-bound; more blocks / wider vectors did not help). Writes are posted and cheap.
- After the Stage 1 slot move (both cards on CPU root ports): check `nvidia-smi topo -p2p r` / `cudaDeviceCanAccessPeer`.
  If P2P is allowed, the AR becomes "each card writes its partial straight into the peer's memory, spins on a local
  flag" - one posted write per direction, no reads over PCIe.
- If P2P stays off: CPU relay through BAR1. GDRCopy maps GPU memory (BAR1, 16 GB on the K40) into the CPU address
  space; CPU writes through it are fast (one GDRCopy fork's benchmark: ~9.5 GB/s write vs ~1.5 MB/s read, GPU
  not stated). A spinning host thread copies each card's partial (written to pinned host memory by the card) into the
  peer's device buffer and sets a device-side flag; the GPUs then only poll local memory. Needs the gdrcopy kernel
  module (install -> owner approval), one spare CPU core (the Xeon has 4), and a check that GDRCopy still supports
  driver 470 / Kepler (its README says Kepler or newer data-center GPUs; not verified for current releases).
- Estimate: AR ~28 -> ~10-12 us x 80 = ~1.3 ms/token. Do the slot move first, then re-measure before building this.

### D. Prefill: measure first, then chunked GDN / AR overlap - TTFT, potentially 1.5-2x pp
- Rough budget of one 512-token ubatch at 194 t/s = 2.64 s (tensor 50/50), per card, estimates: dense SGEMM
  ~0.93 TFLOP at ~3 TFLOPS ~0.3 s; grouped MoE GEMM ~0.2-0.4 s (0014 numbers halved); 80 AllReduces of
  512 x 2048 floats = 4 MB each through the K40c's x4 gen2 link, ~2-3 ms each -> ~0.2 s; attention/glue small at short
  context. That leaves ~1.5 s unexplained -> **profile pp512 with kprof3 by kernel class before choosing**.
- Suspect 1, GDN: on Kepler prefill runs the recurrent kernel, sequential over tokens (`gated_delta_net.cu`, loop over
  n_tokens; the chunked `gated-delta-net-mma.cu` is only enabled for Ampere+/RDNA/CDNA). If it is large: a chunked
  fp32 GDN (WY form, chunk 64: beta*K*K^T, solve (I+A), w/u factors, inter-chunk state sweep - reference math in
  flash-linear-attention and Megatron-Core's gdp chunk ops) turns 512 dependent steps into small FFMA GEMMs.
  Chunk-boundary states are also free prefix-cache checkpoints.
- Suspect 2, AllReduce traffic: overlap it by splitting the ubatch in two halves on two streams (reduce half A while
  half B computes; segment compute ~33 ms vs AR ~2-3 ms, so it hides fully). F16 wire for prefill only is the cheap
  alternative but failed the KLD gate for decode (0.025); untested for prefill.
- Suspect 3, dense prefill GEMM: dequant to F32 + cuBLAS SGEMM. KeplerAs' hand-written SGEMM reached 3104 GFLOP/s,
  88 % of peak and 15 % over cuBLAS on GK110 (PPoPP'17) - the ceiling of a better GEMM is ~15 %, not more.
- `-ub 1024/2048` is already in PLAN (Stage 2).

### E. Prefix caching for aeon-assistant - TTFT, config + client rules, no kernel work
- The pinned upstream server already checkpoints hybrid/recurrent state: a checkpoint at the start of the last user
  message and 4 (+ n_ubatch) tokens before the prompt end (`server-context.cpp`, ref. PR 20288), restored when a new
  prompt shares the prefix (`server-slot-sched.cpp`, with the pos_max workaround for recurrent memory that issue
  22384 asked for). Host RAM prompt cache: `--cache-ram` (PR 16391), `--ctx-checkpoints` (default 32),
  `--checkpoint-min-step` (default 8192), `--slot-save-path` also stores the checkpoints.
- Client rules so the cache hits: system prompt stable; RAG snippets in the *last user message*, never in the system
  prompt (that invalidates everything after it); history sent back byte-identical. If the client strips the thinking
  block from earlier replies, the prompt diverges at the reply and falls back to the last-user-message checkpoint
  (issue 22384, maintainer: enable `preserve_thinking` for this model).
- Untested here: checkpoint save/restore under `-sm tensor` (meta backend) together with the MTP draft state.
  Size: recurrent state of Qwen4 is 63-70 MiB per slot (seppia), a restore from pinned host RAM is milliseconds.
- First step: one server run with two turns of a real assistant conversation, check `n_past` / prompt timings in the
  log for the second turn.

### F. Keep the token on the GPU - est. +2-4 % now, less after the Xeon
- seppia's decode loop: one host sync per speculative round, accepted tokens stay on the GPU, a double-buffered
  pipelined width-1 graph. llama.cpp pays a host round trip per token (logits -> sampling -> next batch).
- Under `-sm tensor` backend sampling is refused because the meta backend has no all-gather. An AllReduce of disjoint
  zero-padded slices *is* an all-gather: each card writes its top-k (value, id) pairs into its half of a small buffer,
  zeros elsewhere, one AR, then sampling on the device. Payload ~2 x 64 pairs, ~8 us with the existing AR.
- Plain decode can then launch the next graph before the host has the token (get_rows reads the id from device
  memory; positions are host-predictable). MTP needs device-side acceptance (seppia uses CUDA 12.8 conditional graph
  nodes; not available here), so only plain decode or a two-variant scheme.

### G. Activation sparsity on the dense q8_0 matrices (TEAL) - ceiling +5-10 %, quality risk
- Dense q8_0 is the biggest class (1.86 of 3.0 GB/token). TEAL (ICLR'25): training-free magnitude thresholding of
  hidden states, 40-50 % model-wide sparsity with small degradation on Llama-2/3 and Mistral, up to 1.53x / 1.8x
  decode at 40 / 50 %. Kernels that combine it with quantized weights are called hard (2511.04477).
- Skipping input channels only saves work if a skipped x_k skips contiguous weights: needs a K-major repack of q8_0
  (same size, like q8r but blocked over rows). Kepler-friendly: it removes PRMT/FFMA work, not just bytes.
- Cheap gate before any format work: an env-gated kernel that zeroes |x| below a per-tensor threshold in front of the
  dense matmuls, KLD at 20 / 30 / 40 % sparsity on Qwen4 (thresholds calibrated from dumped activations). The model
  is abliterated and hc-normalised, so do not assume the Llama numbers carry over.

### H. Notes for Stage 4 (layer glue / megakernel), from Hazy "No Bubbles" and MPK
- Both replace grid-wide barriers with fine-grained counters: an op increments a counter per finished chunk, the
  consumer waits only for its input chunk (Hazy: MLP intermediate in 4 chunks). MPK builds an SM-level task graph
  with events and pre-enqueues the data-independent tasks.
- Where the time goes (Hazy, Llama-1B, B200, 600 us forward): 250 us storing activations, waiting for consistency and
  loading them; 200 us actual RMSNorm + matvec; 80 setup; 40 warp sync; 30 waiting for weights. I.e. the
  producer->consumer handoff dominates, not launches. MPK end to end: 1.0-1.7x (Qwen3-8B A100 14.5 -> 12.5 ms).
- Kepler constraints: no cooperative launch (all blocks must be co-resident or spin-waits deadlock: grid = SMs x
  occupancy), no cp.async (prefetch through LDG into registers/smem or `prefetch.global.L2`), polling with ld.cg /
  volatile + __threadfence. Pages: 48 KB smem per block (112 KB per SM on the K40c) -> 8-12 KB pages, not 16-32.
- Weight prefetch during glue: a segment between two ARs reads ~21 MB per card on average; on-chip room is ~4-6 MB
  (registers 3.8 MB + smem + 1.5 MB L2). Streaming the next GEMV's first ~4 MB while the mirrored small ops run would
  hide ~15 us per segment, ~1.2 ms/token. The in-kernel AR already spins on flags, so "AR + glue + prefetch" in one
  persistent kernel per segment is the incremental path (PLAN Stage 4 first item).

### I. Older ptxas for the hot kernels - cheap A/B, needs a toolkit install
- **Done 2026-12-16: negative** (tg -1.2 % with ptxas 10.2, RESULTS.md).
- Forum reports of CUDA 11 nvcc producing 8-80 % slower code than CUDA 10.x, sm_3x included (no Kepler-specific root
  cause published). Our ~65 % issue efficiency in the MoE GEMV may partly be ptxas 11.8.
- A/B `bench/moe4k.cu`, `bench/q8r.cu`, `bench/gemv_q6k.cu` built with CUDA 10.2 (last fully Kepler-tuned
  generation; driver 470 loads its cubins) vs 11.8; if a kernel wins, build just that .cu with 10.2 ptxas (PTX from
  11.8 -> ptxas 10.2 -> cubin) instead of the whole tree. Do this before any SASS work (Stage 4); KeplerAs exists
  as the PPoPP'17 artifact (PAA-NCIC/PPoPP2017_artifact) - CuAssembler has no confirmed sm_35 support.
- Install of a second toolkit on the rig = owner approval.

### J. Re-check the integer op rates - 30 minutes
- **Done 2026-12-16**: ~93-97 ops/clk for LOP/IADD/PRMT, scheduling-limited in synthetic loops (+25 % with ctrl rewrite) but not in the real GEMVs (RESULTS.md, SASS control words).
- Programming guide table, cc 3.5/3.7 (ops/clk/SM): FP32 FMA 192, int add 160, bitwise AND/OR/XOR 160, shift 64,
  compare/min/max 160, 8/16-bit -> 32-bit int conversion 128, other conversions (incl. int <-> float) 32,
  IMAD 32, popc 32, shuffle 32, vabsdiff4 160, other SIMD video 32. (Extracted from the 11.8 guide via a summary;
  verify against the PDF.)
- `bench/opthr.cu` measured LOP ~85 with chained AND->XOR pairs. If an independent-operand variant reaches ~160,
  the unpack ceiling is issue / dual-issue / register-bank scheduling, not the unit rate - which is exactly what
  only I (ptxas) or SASS can move. If it stays ~85, the guide value does not hold for this mix and SASS gains less.

### K. MTP acceptance at real settings, and a draft head tuned to this target - est. +4 % at 80 -> 88 %
- The MTP head (and DFlash2) were trained on the base model; acceptance is 77-82 % at temp 0 on the abliterated
  target (RESULTS). Self-distillation of the 1-layer head on the target's own outputs is the usual fix (EAGLE-style
  drafters are trained on target generations). Each +0.01 acceptance at n-max 1 is ~+0.5 % t/s; it also lowers the
  bar for n-max 2.
- Needs a PyTorch-capable GPU for training (not the K40s) and hidden-state dumps from the rig -> owner decision.

### L. PLE page faults - verify after the RAM upgrade
- The rig has 4 GB RAM and the 11 GB PLE table is mmapped; node-exporter shows 100-300 major page faults/s during
  today's benchmark windows (model loads included, not separated). A cold PLE row on the token's critical path is a
  SATA read. After the 16 GB upgrade (sticks on the way): check the per-run `majflt` delta of the process
  (/proc/<pid>/stat field 12) during a steady decode, consider `--mlock`.

## 2. Existing PLAN items in the light of the above
- n-max 2: with our pass costs (2 tokens 1.14x, 3 tokens 1.55x of one, target only, geometric acceptance) k = 2
  beats k = 1 only above ~0.81 acceptance; we measure 0.61 for the 2nd draft. So n-max 2 needs both A (cheaper
  3-token pass) and K (higher acceptance), not one of them.
- Wide-draft / tree speculation: MoE-Spec (2602.16052) caps the experts loaded per layer during verification
  (+10-30 % over EAGLE-3), but for trees of 31-511 tokens; at 2-3 token passes a cap never binds. Stays blocked as
  PLAN says.
- ik_llama.cpp `-sm graph` (its tensor parallelism, PR 1022): on 2x3090 GLM-4.5-Air TG 60.5 vs 91.8 t/s for layer
  split at depth 0, faster only past ~20k context; PP +13 % at depth 0, +59 % at 28k. Our tensor mode already beats
  layer split at depth 0 (41.5 vs 35.1) - nothing to borrow there.
- seppia: per-expert LRU cache irrelevant (all experts in VRAM); PLE from pinned host memory overlapped behind
  layer 0 at "0.005 ms" GPU cost confirms the PLAN UVA item; KV codecs / FP8 / MMA kernels do not transfer.

## 3. Other implementations looked at
| project | what it is | usable here |
|---|---|---|
| seppia (sfumato-ai) | single-binary Qwen4-35B-A3B engine, sm_86+ | ideas only (BUSL): token stays on GPU (F), prefix tiers + checkpoints every 4096 tokens (E), PLE UVA |
| ik_llama.cpp | llama.cpp fork, CPU/hybrid focus | SER rule (B); `-sm graph` not better than ours |
| Hazy megakernel, MPK (OSDI'26) | persistent whole-model kernels, H100/B200 | design for Stage 4 (H); code needs cp.async/NVSHMEM |
| ollama37 | Ollama fork for cc 3.7 on CUDA 11 | stock llama.cpp kernels, nothing beyond this repo |
| KeplerAs (PPoPP'17 artifact) | GK110 assembler, SGEMM 88 % of peak | Stage 4 SASS, prefill GEMM ceiling (D) |
| flash-linear-attention, Megatron gdp, cuDNN FROST | chunked GDN prefill (tensor cores) | the math for an fp32 chunked GDN (D) |
| GDRCopy | CPU mapping of GPU memory via BAR1 | AR relay if P2P stays off (C) |
| vLLM / SGLang / ktransformers / PowerInfer | serving / CPU-GPU MoE offload | no: need sm_70+ or a strong CPU |

## 4. Suggested order
1. Measurements with existing tools (no new code): pp512 kernel profile (D), verify-pass expert union (A),
   two-turn server cache check (E), opthr LOP variant (J), majflt after the RAM upgrade (L).
2. A, B, F; E is mostly on the aeon-assistant side.
3. Stage 1 hardware (Xeon, slot) incl. the P2P check -> C.
4. D according to the profile.
5. G quality gate; I after the owner OKs a CUDA 10.2 install.
6. Stage 4 with the notes in H.

## Sources
- MoE speculative decoding: https://arxiv.org/abs/2610.34440 , https://arxiv.org/abs/2610.38981 ,
  https://arxiv.org/html/2602.16052v1 (MoE-Spec), https://arxiv.org/html/2510.10302v2 (SP-MoE)
- ik_llama.cpp: https://github.com/ikawrakow/ik_llama.cpp/pull/239 , https://github.com/ikawrakow/ik_llama.cpp/pull/1022
- Megakernels: https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles , https://arxiv.org/abs/2512.22219 (MPK)
- seppia: https://github.com/sfumato-ai/seppia (DESIGN.md, docs/PERF_ENGINEERING.md, docs/specs/batched_decode.md)
- TEAL: https://arxiv.org/abs/2408.14690 ; quantized activation sparsity: https://arxiv.org/pdf/2511.04477
- llama.cpp prompt cache / checkpoints: https://github.com/ggml-org/llama.cpp/pull/16391 ,
  https://github.com/ggml-org/llama.cpp/issues/22384 , server README
- GDN chunked math: https://github.com/fla-org/flash-linear-attention ,
  https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.ssm.ops.gdp.chunk.html
- GDRCopy: https://github.com/NVIDIA/gdrcopy ; KeplerAs: https://forums.developer.nvidia.com/t/kepleras-is-opensource-now/46471
- Kepler: https://docs.nvidia.com/cuda/archive/11.7.1/kepler-tuning-guide/index.html , CUDA 11.8 programming guide
  (arithmetic instruction throughput); CUDA 11 codegen regressions:
  https://forums.developer.nvidia.com/t/nvcc-produces-a-significantly-slower-binary-in-cuda-11-compared-to-cuda-10-1/141388
