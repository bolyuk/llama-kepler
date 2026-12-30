# llama-kepler

A reproducible **patch series**, custom CUDA kernel suite, profiler, and benchmark harness for running modern LLMs on **NVIDIA Kepler GPUs** (**Tesla K40 / K80**, `sm_35` / `sm_37`, Driver `470.x`, CUDA `11.8`) on top of [`llama.cpp`](https://github.com/ggml-org/llama.cpp).

Rather than maintaining a diverging fork, `llama-kepler` is structured as an ordered series of `git format-patch` commits (`patches/0001..0160`) applied cleanly on top of a pinned upstream `llama.cpp` commit (`1c67757`). Any individual change can be inspected, toggled via environment variable, or reverted cleanly.

---

## Headline Results

Measured on **2× Tesla K40** (24 GB VRAM total, ECC off, stock `875 / 3004 MHz`, PCIe Gen3 x8, **no P2P**) running **Qwen4-35B-A3B** (33.1 GB GGUF, 56.4B total params including CPU-resident n-gram embeddings; 40 layers: 30 Gated DeltaNet + 10 sparse attention with indexer, 256 MoE experts top-8 + shared expert, 1-layer MTP draft head):

| Metric | Start (`2026-12-15`, stock / initial) | Current (`patches 0001–0159`) | Gain |
|---|---:|---:|---:|
| **`llama-server` decode (MTP, short ctx)** | ~28.0 t/s *(no MTP)* | **~82.4 t/s** *(head_test, 2 drafts; **89.3 t/s** short 64-tok requests)* | **~2.94×** |
| **`llama-server` code edits / copies (MTP + SAM)** | — | **106–115 t/s** | — |
| **`llama-server` decode after 98k prompt** | OOM | **~74.5+ t/s** | — |
| **Plain decode (`llama-bench tg128`, no MTP)** | ~27.5 t/s *(stock)* / 35.1 *(layer split)* | **~55.3+ t/s** | **~2.0×** |
| **Prompt processing (`pp4096`, `-ub 1024`)** | 143 t/s *(pp512)* | **~469–476 t/s** *(452 t/s over a full 98k prompt, 217 s)* | **~3.3×** |
| **Max context in 24 GB VRAM (`q8_0/q4_0` K/V)** | 32k | **102,400** in VRAM; **409,600** with K/V in host RAM *(380k prompt at 374–381 t/s, then **65–68.6 t/s**, short turns `-25..35%` latency, `-1.0 GiB` RAM via `V=q4_0`)* | **12.8×** |
| **Vision input (`mmproj-F16`, lossless GPU-streamed)** | 12.2 s (`512×384`) / 69.8 s (`1600×1200`) CPU | **1.84–2.4 s** (`512×384`) / **6.9–8.0 s** (`1600×1200`, `0 MiB` extra startup VRAM) | **5–10×** |

Every landed patch is verified on hardware with alternating A/B benchmarks, `test-backend-ops`, paired KLD / ΔNLL checks against the measured noise floor, and byte-identical greedy output checks (MD5) where lossless. See [`RESULTS.md`](RESULTS.md) for the complete measurement log.

---

## Target Hardware & Software Requirements

Kepler (`sm_35` / `sm_37`) lacks `dp4a`, Tensor Cores, FP16 math, cooperative groups, and modern CUDA toolkits. `llama-kepler` is built specifically around those constraints:

- **GPUs:** NVIDIA Kepler (`cc 3.5` / `cc 3.7` — e.g. Tesla K40m, K40c, K80). Built with `-DCMAKE_CUDA_ARCHITECTURES=35`; `sm_35` SASS executes natively on `cc 3.7` as well. **ECC off** is strongly recommended for both bandwidth and VRAM capacity.
- **Driver & Toolkit:** NVIDIA Driver **470.x** (final Kepler branch) + **CUDA 11.8 Toolkit** (final toolkit supporting `sm_35`).
- **Reference Test Rig:** Dual Tesla K40 (`K40m` GK110B `cc 3.5` + `K40c`, which reports `cc 3.7` like GK210), PCIe Gen3 x8 each, **no P2P** (`cudaDeviceCanAccessPeer == 0`), Intel Xeon E3-1220 v2 (4 cores, AVX/F16C, no AVX2/FMA), 16 GB DDR3.

---

## What Made the Difference

### 1. Kepler-Specific Quantized GEMVs & Weight Layouts
- **Custom `sm_35` quantized GEMVs** (`q4_K`, `q5_K`, `iq4_xs`, `q6_K`) avoiding slow integer unpack sequences where Kepler's `PRMT`/`LOP`/`SHR` pipes are 2–3× narrower than `FFMA`.
- **Row-repacked `q8_0` (`q8r`, `0029`) & multi-column `q8r_t2` (`0057`):** eliminates stack spills (`STACK:0 LOCAL:0`) and keeps `x` in registers across persistent row groups; sibling GEMVs grouped in single launches (`0070`, `0108`).
- **K-split `q6_K` `lm_head` (`0056`):** cuts 2-token verify `lm_head` on K40m from `2868 µs` to `1880 µs`.
- **Register-resident MoE expert kernels (`0107`):** keeps input `x` in registers and unpacks 4 scales at once with zero extra VRAM.

### 2. Multi-GPU Tensor Split without P2P
- **In-kernel PCIe host-staging AllReduce (`0034`, `0060`):** low-latency 8 KB decode AllReduce over pinned host memory using `ld.global.cv` acquire semantics (no P2P required).
- **Deferred AllReduce fusion (`0046`):** merges the AllReduce wait directly into the subsequent hyper-connection update + RMSNorm kernel.
- **Int16 prefill AllReduce wire (`0092`, `0104`):** halves PCIe traffic on prompt batches (+5.4% prefill) with NaN-safe conversion.

### 3. Kernel Fusions & Pre-Volta CUDA Graphs
- **CUDA Graphs on Kepler (`GGML_CUDA_GRAPHS_PRE_VOLTA=1`):** per-`n_tokens` decode graph cache (`0058`, `0067`), LRU executable cap (`0076`), and device-resident token updates (`0046`) so graphs replay without host stalls.
- **Layer-island fusions:**
  - Entire hyper-connection site (`AR + hc_post + norm + hc_pre`) + MoE router/top-8 in one launch (`0040`, `0046`, `0105`, `0109`, `0112`, `0115`; 79 of ~82 sites fused).
  - Fused F16 MoE router + late-softmax top-8 (`0061`, skips 248 `expf`s, 100.0% top-1 match).
  - Larger `n_kv` graph step (`KG_KV_STEP=1024`, `0113`, `+3.4%` decode by cutting 75% of mid-generation graph rebuilds).
  - Gated DeltaNet epilogue (`0042`), MoE tail (`0045`), and cold-I-cache launch geometry tuning (`0081`, `0089`).

### 4. Speculative Decoding (MTP + SAM) & Logits Pruning
- **2-bit bit-plane sketch for `lm_head` (`0041`, `0051`, `0062`):** screens the 248k vocabulary using `popc` bit-planes and runs exact `q6_K` rescoring on top candidates (`+4–6%` end-to-end, `100.0%` top-1 agreement).
- **GPU top-M logits transfer & CPU prefilter (`0036`, `0052`–`0054`):** avoids copying full 248k-float logits rows over PCIe on every verify/draft step.
- **Zero-GPU-cost Suffix Automaton (`SAM`) + 1-step MTP hybrid (`0068`, `0097`, `0117`):** up to 131k-token window, deferred head catch-up (`KG_MTP_DEFER=120`) and miss backoff (`KG_MTP_SAM_PAUSE=8`); reaches **106–115.6 t/s** on verbatim code edits / copies while staying lossless.

### 5. 100k Context in 24 GB VRAM & Fast Prefill
- **Compact QSA indexer cache, cell-list attention & dedicated decode/top-k kernels (`0082`–`0088`, `0102`, `0118`, `0123`, `0124`):** unlocks `-c 102400` with `q8_0` K/V on dual K40s and sustains **~73 t/s after a 98k prompt**.
- **Prefill acceleration (`143 → 472–478 t/s`):** grouped expert GEMM with shape-sorted tiles (`0014`, `0044`, `0090`, `0121`, `0125`), register-resident prompt Gated DeltaNet (`0119`, 3× kernel speedup), register-tiled & prefetched sparse prefill attention and indexer (`0093`, `0094`, `0122`), transposed-weight cuBLAS SGEMMs (`0099`, `0100`), async SSD n-gram read-ahead (`0120`), KV-only draft-head prefill (`0126`–`0128`), and hyper-connections split over the cards by tokens (`0129`).

---

## Quick Start

### 1. Build

```bash
# Clones llama.cpp (if needed), checks out pinned commit 1c67757 (an existing branch `kepler` is renamed),
# applies patches/0001..0160, and builds with CUDA 11.8 for sm_35.
CUDA=/opt/llm/cuda-11.8 ./build.sh /path/to/llama.cpp
```

> **CPU flags note:** `build.sh` disables AVX2/FMA/BMI2 (`-DGGML_NATIVE=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_BMI2=OFF`) for older Ivy Bridge / Sandy Bridge hosts. On Haswell+ hosts, enable `-DGGML_NATIVE=ON` for faster CPU embedding lookups and sampling.

### 2. Run (`llama-server` on 2× Tesla K40)

```bash
GGML_CUDA_GRAPHS_PRE_VOLTA=1 \
KG_MTP_SKETCH=1 \
./build-sm35/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B.gguf \
  -sm tensor -ts 50/50 -ngl 99 -fa 1 \
  -ot per_layer_token_embd=CPU \
  -c 102400 -ub 1024 \
  -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -np 1 \
  --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-n-ubatch 256 \
  --host 127.0.0.1 --port 8080
```

**400k context, as in production** (K/V in host RAM, two drafts per round, images on the GPU; needs 16 GB of host RAM):

```bash
GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 \
KG_KV_HOST=1 KG_KV_SLOT_MIB=250 KG_MMPROJ_TIER=1 \
./build-sm35/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B.gguf --mmproj /path/to/mmproj-F16.gguf --image-max-tokens 1024 \
  -sm tensor -ts 50/50 -ngl 99 -fa 1 -ot per_layer_token_embd=CPU \
  -c 409600 -ub 1024 --spec-draft-n-ubatch 256 --ctx-checkpoints 8 --cache-ram 512 \
  -ctk q8_0 -ctv q4_0 -ctkd q8_0 -ctvd q8_0 -np 1 --reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max 2 --host 127.0.0.1 --port 8080
```

> **Network:** the server listens on this machine only. For access from outside add `--host 0.0.0.0 --api-key <key>`, there is no other protection.

> **Short-context / 16 GB+ headroom:** omit `-c 102400` (e.g. use `-c 32768`) if you do not need 100k context or want room for higher `KG_GRAPH_MAX_INST` / multi-draft experiments.

### 3. Key Runtime Environment Variables

Most optimizations are enabled by default and can be A/B-tested or disabled individually:

| Variable | Default | Description |
|---|---:|---|
| `GGML_CUDA_GRAPHS_PRE_VOLTA` | `0` | Set to `1` to enable CUDA Graphs on Kepler (`sm_35`/`sm_37`). |
| `KG_MTP_SKETCH` | `0` | Set to `1` to enable bit-plane sketch `lm_head` on the MTP draft head (`0041`, `0051`). |
| `KG_TARGET_SKETCH` | `1` | 2-bit bit-plane sketch + exact rescore for target `lm_head` (`0062`). Set `0` to disable. |
| `KG_ROUTER_F16` | `1` | Fused F16 MoE router + late-softmax top-8 (`0061`). |
| `KG_HC_FUSE` | `1` | Fused `hc_post` + RMSNorm and `hc_up` + `hc_pre` kernels (`0040`). `0` also turns off the next one. |
| `KG_HC_SITE` | `4` | Whole hyper-connection site in one launch, for 2 up to this many tokens (`0105`, `0109`, `0112`). `0` = off. |
| `KG_SITE_ROUTER` | `1` | MoE router + top-8 as the last phase of the site kernel, 2 tokens (`0115`). `0` = own launch. |
| `KG_MTP_DEFER` | `120` | Rows the MTP head may put off during suffix drafts (`0117`, before: 16). |
| `KG_MTP_SAM_PAUSE` | `8` | Pause after a suffix draft with no accepted token: twice this, doubled per miss (`0117`). `0` = off. |
| `KG_GDN_PP` | `32` | Delta net kernels for prompts from this many tokens on (`0119`). `0` = off. |
| `KG_QSA_LISTS_PP` / `_MID` / `_DEC` | `1.9` / `4.0` / `1.9` | Cell lists instead of a dense mask from this multiple of the selected cells on: 256+ tokens / 5-255 / decode (`0118`, `0123`). |
| `KG_QSA_DEC` | `16` | Up to this many queries x K/V heads the sparse attention uses the decode kernel (`0123`). `0` = off. |
| `KG_ID_GEMV_MAX` | `64` | Up to this many tokens the experts run as one GEMV per token, above in the grouped kernel (`0043`, `0121`). |
| `KG_READ_AHEAD` | `2048` | Prompt tokens whose n-gram rows the server reads from the disk ahead of the batch (`0120`). `0` = off. |
| `KG_MTP_CROP` | `5` | From this many tokens on the draft head only stores K/V for tokens without output (`0126`, `0127`). `0` = off. |
| `KG_MTP_SKIP_ROWS` | `1` | The last block of the target only stores its caches for prompt tokens the draft head does not read (`0128`). `0` = off. |
| `KG_HC_SPLIT` | `256` | From this many tokens per batch each card computes the hyper-connections of its half of the tokens (`0129`). `0` = off. |
| `KG_TSK_T` | `64` | Candidates per block of the target lm_head sketch (`0072`; 16 before `0130`). More = closer to the exact tail. |
| `KG_Q8R_COLS` | `40` | Up to this many tokens per batch the dense weights run on the column GEMV instead of an unpack + SGEMM (`0131`). |
| `KG_CKPT_JOIN` | `8` | `llama-server`: up to this many tokens in front of the last user message share its batch (`0131`). `0` = own batch and checkpoint. |
| `KG_STATE_STAGED` | `1` | Sequence states move through two pinned halves per card, both cards at once (`0131`). |
| `KG_GRAPH_MAX_TOKENS` | `4` | Wider batches are not captured as CUDA graphs (`0131`). `0` = no limit. |
| `KG_KV_STEP` | `1024` | Step of `n_kv` in decode graphs (`0113`), 4 times that from 4096 cells on (`0130`); each step rebuilds the captured graphs. `0` = 256, as upstream. |
| `KG_MTP_SAM` | `1` | Zero-GPU Suffix Automaton drafter alongside 1-step MTP (`0068`, `0097`). `KG_MTP_SAM_MIN` sets min match length (default `12`). |
| `KG_LOGITS_TOPM` | `64` | Per-card GPU top-M logits transfer for verify (`0054`). Set `0` to copy full rows. |
| `KG_GRAPH_CACHE` | `1` | Per-`n_tokens` decode graph cache (`0058`). |
| `KG_KV_HOST` | `0` | `1` = K/V of the attention layers in host RAM, the cells in use in VRAM: contexts of 256k and 400k on two K40 (`0142`, `0144`). Two cards, `q8_0` K/V, `-np 1`; ~3 / 4.2 GiB of pinned RAM. |
| `KG_CKPT_USER` | `1` | The context checkpoints around the last user message are never dropped, so the next message does not read the whole chat again (`0145`). `0` = old behaviour. |
| `KG_MTP_CTX` | `32768` | Cells of the draft cache (`0143`), at least 16384. `0` = as many as the target. |
| `KG_KV_SLOT_MIB` | `310` | VRAM per card for that table of cells (`0142`). |
| `KG_AR_PRESEND` | `1` | While one card evaluates or captures a round, the other keeps its fused kernels, so greedy texts are reproducible (`0140`). `0` = as before. |
| `KG_GRAPH_MAX_INST` | `200` | Max cached `cudaGraphExec_t` per device (`0076`; 120 before `0139`; `0` = unlimited). |
| `KG_MTP_ADAPT` / `KG_MTP_ADAPT_DOWN` / `KG_MTP_EVICT_P2` | `0.60` / `0.50` / `0.55` | With `--spec-draft-n-max 2`: probability to draft a second token, drop back to 1, and abort a low-confidence 2nd draft before verify (`0098`, `0137`, `0153`). |
| `KG_QSA_COUNTS` | `1` | The sparse attention indexer gets the number of visible pools instead of a mask (`0138`). Only the Kepler kernels take it: set `0` on newer cards. |
| `KG_QSA_TABLE` | `0` | `1` = always build the table of pool cells, also when the cells are in order (`0138`). |
| `KG_QSA_SLICE` | `256` | Tokens of a prompt batch that are scored at once (`0138`). `0` = all. |
| `KG_GRAPH_MERGE` / `KG_GRAPH_FIRST` | `8` / `1` | Merged CUDA graphs across deferred-AR subgraphs with a short `[0,1)` prologue, exact `total_weight`, small-first LRU eviction, and capture-both-before-launch (`0148`). `KG_GRAPH_MERGE=0` disables. |
| `KG_QSA_T3` / `KG_TOPK_MB` / `KG_QSA_SHARD` | `1` / `1` / `45` | Dedicated `T=3` QSA decode indexer, 3-stage multi-block `float4` top-k, and 45/55 sharded QSA decode + 4 KB/tok pinned-RAM merge for `ncols >= 16384` on 2-GPU tensor split (`0149`, guarded by `ggml_cuda_has_2gpu_ar()`). `0` disables each. |
| `KG_MMPROJ_TIER` | `0` | `1` = GPU-streamed `mmproj-F16` weights in pinned host RAM + compute buffer aliased into `kepler-kvtier`'s VRAM table (`0151`, requires `KG_KV_HOST=1` and `KG_KV_SLOT_MIB >= 250`). `5–10×` faster image encoding with `0 MiB` extra startup VRAM. |
| `KG_KT_WA` / `KG_KT_PARV` / `KG_KT_FREQ` / `KG_KT_CHUNK_MAX` | `1` / `1` / `1` / `64` | `kepler-kvtier` decode write-allocate, parallel K+V warp fill (`V=q4_0`), 2-bit freq + sink (`0..63`) eviction (`0152`), and 4-query chunking of short deep-chat turns (`5..64` tok) without `kt_forget` (`0156`). |
| `KG_TSK_FAST` / `KG_TSK_GLOB` | `1` / `0` | Persistent `PRMT` `Q6_K` target/draft `lm_head` sketch rescore (`0154`; `4.8–6.1×` faster kernel) and opt-in global top-K candidate cap. |
| `KG_DCACHE_KEEP` | `1` | Keep per-`n_tokens` `decode_cache` across prefill ubatches (`0157` + `0158` meta relink; `+3%` `head_test`, `+12.3%` short requests). `0` = reset on prefill. |

---

## Notable Negative Results (Saved You the Time)

Documented with full numbers in [`BRIEF.md`](BRIEF.md) and [`RESULTS.md`](RESULTS.md):

- **Hand-patched Kepler SASS control words:** `+22–27%` on synthetic int/FFMA microbenchmarks, `0%` end-to-end.
- **2-token MoE expert deduplication:** consecutive tokens share only 3–4 of 8 experts; dedup kernels lost `-3%` due to extra `x` traffic.
- **Texture unit / BC4 expert dequantization:** `8–10%` slower on `q8`; BC4 rejected by driver 470 in this path.
- **CPU-relay AllReduce / GDRCopy / wider vectors:** slower or neutral vs in-kernel host-staging polling on 8 KB decode payloads.
- **Requantizing `q8_0` dense layers to K-quants:** slower on Kepler because integer unpacking costs ~3× the FMAs.
- **F16 / BF16 decode AllReduce wire:** BF16 failed KLD (`0.026`); FP16 was KLD-clean but only `+0.3–0.5%` end-to-end because K40m is on the critical path.
- **Multi-step drafters (`DFlash2`, `ngram-mod`, three or more tokens from an MTP head):** acceptance too low on the target model; 3–4 token verify on Kepler costs 1.5–2× a 2-token pass. A second draft token does pay with a tuned head, but only where the head is sure (`0137`, `0139`).

---

## Repository Layout

| Path | Purpose |
|---|---|
| [`build.sh`](build.sh) | Clones `llama.cpp`, checks out pinned commit, applies `patches/*.patch`, builds for `sm_35`. |
| [`patches/`](patches/) | Ordered `git format-patch` series (`0001`–`0160`) on top of upstream `llama.cpp`. |
| [`bench/`](bench/) | Standalone Kepler CUDA microbenchmarks, A/B scripts, and `kprof3.cpp` (`LD_PRELOAD` per-kernel GPU timer for rigs where `nvprof` / Nsight fail). |
| [`tools/`](tools/) | `gpu-watchdog.sh` (thermal guard at 82 °C + `/slots` hang recovery), `spillgate.py` (lists kernels that spill more than the saved baseline), KLD/bit-flip helpers. |
| [`BRIEF.md`](BRIEF.md) | One-page architecture, results, and negative-results summary. |
| [`RESULTS.md`](RESULTS.md) | Full chronological log of every benchmark, KLD check, and rejected experiment. |
| [`PLAN.md`](PLAN.md) | Active engineering roadmap and open optimization items. |
| [`PLAN-OLD.md`](PLAN-OLD.md) | Closed plan rows and the old queue (history). |
| [`DONE.md`](DONE.md) | Completed and closed queue items with measurements. |
| [`TOTEST.md`](TOTEST.md) | Unverified hypotheses and first-check criteria. |

---

## Verification & Quality Gates

- **Correctness:** every kernel change must pass `test-backend-ops` against the CPU reference and maintain zero local/stack register spills (`tools/spillgate.py`, `STACK:0 LOCAL:0`).
- **Output parity:** lossless optimizations are verified for byte-identical greedy output (`md5sum`) and identical draft/accept counters in `llama-server`.
- **Quantization / approximation gates:** lossy optimizations (sketch `lm_head`, F16 router, `q8_0` K/V, int16 prefill wire) are gated by paired KLD + ΔNLL measurements on multi-domain text (code, English, Russian) against the measured noise floor.

---

## Upstream & Licensing

This repository is licensed under the [MIT License](LICENSE). The patch series in `patches/` applies to [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (also MIT License).
