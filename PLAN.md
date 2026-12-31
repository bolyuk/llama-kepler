# Plan: open work for Qwen4-35B-A3B on two K40s

Single-model project: anything that helps only this model is in scope. Numbers and negatives: RESULTS.md; patch log: DONE.md; how to check an idea: TOTEST.md;
Colab weight-adaptation / distillation track: COLAB-PLAN.md; all closed rows and the old queue: PLAN-OLD.md. Work through the list without asking between items (owner); push after each finished item. "est." = not measured.

## Status (2026-12-30, patches up to 0160, in production)
- `head_test` **`82.41 t/s`** (was `77.28` in `0151`, **`+5.13 t/s` / `+6.64 %` lossless**; `10x64-tok` short requests **`89.3 t/s`**, `+12.3 %`; 10-text mean **~88–90 t/s** with head A1 & up to 2 drafts); prompts **469–476 t/s**; 15-tok turn **271 ms**; 98k prompt 453 t/s then **74.5+ t/s**; 380k–405k prompt **374–381 t/s** then **64.7–68.6 t/s** (short deep-chat turns `-25..-35 %` prompt latency, `+3.4..+7.5 t/s` warm decode); edits and copies **106.4–115 t/s**; back to a 380k chat in 9 s; **images on GPU (lossless `mmproj-F16`)**: `512x384` in **1.84–2.4 s** (was 12.2 s, `5-6.6x`), `1600x1200` (996 tok) in **6.9–8.0 s** (was 69.8 s, `9-10x`).
- Production runs **0160** (`d0bbd4e`; new experts in layers 0-23, live 83.66 t/s, 24.1 ms per round) on top of 0159 (fixes wrong K/V in the cell table of 0152-0158) with 400k, **`K=q8_0, V=q4_0`** (`-1.0 GiB` host RAM, `-23.5 %` disk chat cache), **GPU-streamed `mmproj` (`KG_MMPROJ_TIER=1`, `KG_KV_SLOT_MIB=250`, `62,144` hot KV slots/layer)**, head A1, up to two drafts (`0153` post-draft2 abort-to-T2 gate), chat cache on disk, merged CUDA graphs (`0148`), 45/55 sharded QSA decode + 8B local-mirror merge (`0149`, `0155`), KV-tier write-allocate + parallel K+V fill + short-turn chunking (`0152`, `0156`), persistent `PRMT` `Q6_K` sketch rescore (`0154`), and `decode_cache` keep + meta relink (`0157`, `0158`) since 2026-12-30 (`BIG=2 NMAX=2 CTV=q4_0 SLOT_MIB=250 MMTIER=1 bench/fulltest.sh` **17/17 PASS** in `31m24s`: `pp4096 469.32`, **`decode 82.41`**, `turn 271 ms`, 380k `374 t/s` -> `64.7 t/s`, `cancel 1/1`, edits `106.40`, `30/30` images, `0` errors, `12074 MiB`, `76 C`).
- Where a round goes (profile of 0136, RESULTS): hyper-connection sites with the exchange 6.9 ms, experts 5.0, dense q8 5.4, delta net 1.9, draft head 1.7.

## A. No owner decision needed (lossless)
| # | item | state |
|---|---|---|
| **A50** | **`kepler-kvtier.cu` 3 lossless fixes: write-allocate in `kt_store` (`n <= 4`), parallel `K+V` warp load in `kt_fill<144>` (`17+9=26<=32`), `__umulhi` reciprocal for `% n_set`** (plus sink pin `0..63` / 2-bit freq from A47) | **done & deployed (`0152`, 2026-12-30, 100 % bit-exact, `STACK:0 LOCAL:0`, `0 MiB` extra VRAM)**: `head_test` `77.38/77.37 -> 77.73 t/s` (`+0.35`, 6/6 faster), `T=0` `82.69/82.63 -> 82.85`, `T=0.7` `77.69/77.78 -> 78.04 t/s` (6/6 faster) |
| **A51** | **Target & draft `lm_head` fast rescore (`kgs2_rescore_st<4,3>`, 8B smem banks, persistent `PRMT` `q6_K`, `STACK:0 LOCAL:0`)** | **done & deployed (`0154`, 2026-12-30, 100 % bit-exact 18/18 hashes, `0 MiB` extra VRAM)**: `bench_a51` `4.8–6.1x` (`-240/-359 us` at `NC=2/3`); `head_test` `78.38 -> 79.19 t/s` (`+1.04 %`), `T=0` `84.66 -> 85.39 t/s`, `T=0.7` `79.20 -> 79.76 t/s` |
| **A52** | **`k_qsa_merge` (`0149`) PCIe reduction: 8B `uint2 {col, val}`, local VRAM mirror (`80 KiB`), fold `k_qsa_sync` into `k_qsa_merge`** | **done & deployed (`0155`, 2026-12-30, `STACK:0 LOCAL:0`)**: standalone `1.86–1.98x` (`16.6->8.9 / 18.9->9.5 us/layer`); 405k steady `66.34 -> 67.98 t/s` (`68.57` with `0156`) |
| **A53** | `kepler_hc_site_q8r` with 1024 threads, less code, cheaper int8 -> float | **closed (2026-12-30):** 1024 threads 72.4 against 66.7 us with 3 tokens; PRMT without FADD -1 % / +5 % (2 / 3 tokens); the q8 loops wait for memory (RESULTS) |
| **A54** | **Deep-chat short turn (`n = 5..64` tokens): chunk in 4-query slices through `kepler-kvtier` hot table without `kt_forget` (`KG_KT_CHUNK_MAX=64`)** | **done & deployed (`0156`, 2026-12-30, `0 MiB` VRAM, 0 new kernels)**: at 92k `-58..-72 ms` prompt + `+7.4 t/s` warm decode; at 405k **`-208..-324 ms` prompt (`-25..-35 %`) + `+3.4..+7.5 t/s` warm decode (`68.57 t/s` steady)** |
| **A55** | **Keep `decode_cache` across prefill ubatches (`KG_DCACHE_KEEP=1`) + relink surviving meta `simple_tensors` after `stc_compute` eviction (`0158`)** | **done & deployed (`0157` + `0158`, 2026-12-30, 100 % bit-exact, `fulltest.sh` 17/17 PASS)**: `head_test` `79.13 -> 81.52 t/s` (`+3.02 %`, `82.41` in fulltest), `10x64-tok` `79.5 -> 89.3 t/s` (`+12.3 %`, `-114 ms/req`), `cancel.py` `texts equal` (`84.4 t/s`) |
| **A48** | **Two-stage `EVICT` post-draft2 abort-to-T2 gate (`KG_MTP_EVICT_P2=0.55`, `KG_MTP_ADAPT=0.60/0.50`)** | **done & deployed (`0153`, 2026-12-30, 100 % lossless, 6/6 deterministic)**: `head_test` `77.38 -> 78.26 t/s` (`+1.14 %`, acc `74.5 %` vs `72.6 %`), `T=0` `82.66 -> 84.25 t/s` (`+1.92 %`), `T=0.7` `77.73 -> 78.59 t/s` (`+1.10 %`) |
| **A46** | **400k HISA 2-level F16 QSA indexer / Canopy exact UB / Twindex** | **closed (2026-12-30, 405k `101,189`-pool hardware gate):** HISA `B=16` recall `84.9 %` (`@8k`) / `93.9 %` (`@16k`), `B=8` `90.6 %` (RoPE breaks spatial locality); Canopy exact lossless UB prunes **`0.00 %`** (`100.0 %` survive); 1-bit `86.3 %`; 2-bit Lloyd `@8k` `99.71 %` (lossy, `+36 MiB/card` for `<= 0.5 ms/r`) |
| **A47** | **2-bit Frequency-Protected 4-way eviction + ECHO intra-layer UVA prefetch** | **closed (2026-12-30, 405k `KT_STAT` + `slotsim_a47`):** part 1 (`2-bit age>>freq + sink pin`) already landed in `0152` (0 sink evictions); entire `kt_fill` across 10 layers at 405k steady is only **`0.55 ms/round`** (`0.50` @ `nq=2`, `0.60` @ `nq=3`), below ECHO's `0.4 ms/r` gate |
| **A49** | **`0x4B000000` (`PRMT+FADD`) for 16 `Q4_K`/`Q5_K` MoE expert layers + 8-byte smem banks on `T=3`** | **closed (2026-12-30, `bench_a49_fast.cu`):** `Q4_K`/`Q5_K` weights already use `PRMT` (`KG_NIB2F`); moving the 4 `I2F` scales to `0x4B000000` slowed K40m `Q4_K GLU` by `+6.1 %` (`+4.1/+5.9 us`); best hybrid saves `<= 0.03-0.05 ms/r`, 8B smem banks neutral (RESULTS) |
| **A45** | **GPU-streamed `mmproj-F16` in pinned host RAM + compute buffer aliased into `kepler-kvtier` VRAM table (`KG_MMPROJ_TIER=1`, `KG_KV_SLOT_MIB=250`)** | **done & deployed (`0151`, 2026-12-29)**: 100 % lossless; `512x384` `12.2 -> 1.9-2.4 s` (`5-6x`), `1600x1200` `69.8 -> 6.9-8.0 s` (`9-10x`), `30` images `~320 -> 58-63 s`, `0 MiB` extra startup VRAM, `fulltest.sh` **17/17 PASS** (`12069 MiB`, `76 C`) |
| **A42** | **400k QSA speedup: 45/55 sharded indexer + dedicated `T=3` + multi-block `float4` top-k + 4 KB/tok pinned-RAM merge** | **done & deployed (`0149`, 2026-12-29)**: `STACK:0 LOCAL:0`, guarded by `ggml_cuda_has_2gpu_ar()`, 100 % bit-exact; **386k steady `60.82 -> 65.28 t/s` (`+7.3 %`, `-1.98 ms/round`)** with `0148`, `fulltest.sh` 380k decode **`66.3 t/s`** (was `62.0`), 100k `74.10 -> 74.54 t/s` |
| **A43** | **Merged CUDA graphs with short prologue (`KG_GRAPH_MERGE=8`, `KG_GRAPH_FIRST=1`, exact `total_weight`, small-first LRU, capture-both-before-launch)** | **done & deployed (`0148`, 2026-12-29)**: 100 % bit-exact; `head_test` `79.00 -> 79.54 t/s` (`+0.68 %`, `-1 MiB` VRAM), `draftlog` 10-text mean `85.15 -> 85.96 t/s` (`+0.95 %`, 8.8x fewer graph evictions) |
| A34 | **two drafts per round: done**, 0137 + 0139-0141, in production: 85 t/s on the mean of ten kinds of text | limits swept again, flat; a third draft token loses 4-5 %; the router inside `kepler_hc_site_q8r<3>` is neutral (RESULTS) |
| A15 | **contexts of 256k and 400k: done, 0142-0144** (full test at 400k with two drafts passed; 23 of 24 answers right in two documents of 380k; prompt of 380k at 379 t/s, then 62 t/s) | - |
| A38 | **chat cache on disk at 400k: done**, 0146 + 0147, in production since 2026-12-29 (owner's yes, 40 GiB) | back to a 380k chat in 9 s instead of ~1000 |
| A39 | **long reading after a new user message: done**, 0145 + `--reasoning-preserve` + 8 checkpoints, in production since 2026-12-29 | 0.4-1.0 s instead of 29-47 s in the test (RESULTS) |
| A40 | upstream #35898: save the outgoing chat also when two chats share a long beginning | **done**, 0146 |
| A41 | upstream #36042: nvcc <= 12.6 drops `#pragma unroll` after a discarded `if constexpr` | **closed**: 16 places, but the machine code stays the same (RESULTS) |
| A33 | new upstream base for the whole series | **not worth it now** (448 commits checked, 2026-12-28): the CUDA speed-ups are for newer cards or for kernels we replaced; take single changes (A40, A41). 36 conflicts in 21 files on 2026-12-25 |
| A35 | one level of Strassen-Winograd on the largest cuBLAS SGEMMs of prompts | **closed**: the seven products alone take 6-43 % longer than the whole one (RESULTS) |
| **A56** | **limits tuned on short contexts only: `KG_MTP_EVICT_P2` / `KG_MTP_ADAPT` and `KG_KT_CHUNK_MAX` above 64, A/B at 380k** | open, no code, one long session (`research/2026-12-30-review-notes.md`) |
| A57 | 400k: carry the top-k threshold over from the last round, collect candidates while scoring | open, low: at most ~0.3 ms per round |
| A58 | images: keep the cuBLAS handle between images, copy the next weights while the card computes | open, measure the handle first |
| **A59** | text loss of the deployed `q4_0_b64` layers 0-23 against the old IQ4_XS file, same text, both files on the rig | **closed 2026-12-31: the deployed file stays.** dNLL +0.0017 +- 0.0009 over 139 blocks (RU, JSON, code, EN), the +0.038 of the Colab corpus is not there. Reasoning and math text not tested |
| A21 | `kepler_gemv_q8r_t2_multi` keeps the loop form that nvcc 11.8 compiled wrongly in 0109 | robustness only, no gain; the current build is bit-identical |
| A5 | expert dedup for 2-3 tokens | **closed at `NMAX=2`** (2026-12-29): `smem`/`__ldg`/`kx8`/`half2` all slower; bit-exact register `kx_glu_pair<0,10>` (96 regs, 0 spills, `0110` I2F) tied E2E (`79.00` vs `79.10/79.15 t/s`, RESULTS) |

Report for `research/2026-12-26-prompt.md` saved in `research/2026-12-26-report.md`; 2026-12-29 audit saved in `research/2026-12-29-audit-qwen4-k40.pdf` and verified in `research/2026-12-29-audit-notes.md`; post-0151 Deep Research + Colab A100 MTP pilot synthesis in `research/2026-12-29-post-0151-research.md`; closed directions recorded in `research/closed-claims.md`.

## B. Owner's word needed
| item | state |
|---|---|
| VBIOS: core clock 875 -> 1000-1050 MHz, memory stays at 3004 | the largest single lever, est. **`-1.76..-2.06 ms/r` (`+8.4-10.0 %` decode -> `93-94 t/s`, `+11.9-14.2 %` prefill)**; upgraded safety checklist below; owner only, very last. K40m alone: est. `-1.20..-1.70 ms/r` (`+4-6 %`, `ab269`), the K40c is the limit then |
| PCIe: MaxReadReq 4096, StreamMemOps | **MaxReadReq=4096 closed (2026-12-29):** `77.78` vs `77.78 / 77.73 t/s` (0.00 ms delta, RESULTS) |
| CI in Jenkins without a GPU: `git am`, compile, spillgate, documented defaults against the code | TOTEST R9; change of the homelab |
| Drafters: DFlash2 (R7) & MTP `blk.40` retrain / EAGLE-3 pilot | **ALL CLOSED (Colab L4 & A100, 2026-12-29/30):** `DFlash2` `p12 = 48.9 %` (< 50 %); Colab A100 pilot (`245k` corpus): `A1 (K=1)` `p1 = 81.4 %` = stock `81.3 %` (saturated, LK neutral), `A2 (K=2, 1/0.25)` `2.365 tok/r`, `B (EAGLE-3 h2+h20+h37)` `2.351 tok/r`, Unsloth head `2.343 tok/r` — all trail already-deployed working **`headA1` (`2.397 tok/r`, `p12 = 59.6 %`)**. Keep `headA1`. |
| `IQ4_XS -> q8r` hot-expert repacking in free VRAM (`130-200 MiB`) | **closed (2026-12-29 research):** 2.00x byte barrier (`1088` vs `544 KiB`/exp -> <= 185/12,288 experts) + flat Zipf (`alpha ~ 0.86-0.93`) + tiny cross-domain Jaccard (`0.032-0.085`) -> `< 0.15 ms/r` static, `+0.05..+0.10 ms/r` slower in LRU, steals 37k-50k KV slots |
| B-UD35 (`C1`) | **custom `imatrix_kepler.gguf` done (2026-12-30), ties current `IQ4_XS`** (`Δ trimmed KLD -0.03/-0.11`, no quality gain to re-quant `IQ4_XS`); Unsloth `47db5944…` still v3.1. Prebuilt `SC117` GGUFs checked 2026-12-29: `UD-Q4_K_XL` OOM, `UD-Q3_K_XL` has `48x IQ3_S`. |

**Changes the quality:**
| item | state |
|---|---|
| **A44** Indexer `kpool` `F16 -> int8` (132 B vs 256 B) for 400k | **closed for speed (2026-12-29):** `bench_qsa_idx.cu` @ 380k `T=2` measured `INT8` `197.5 us` vs `F16` `184.6 us` (`-7 %` slower on Kepler due to `I2F`) |
| A9 V cache in `q4_0` (`q5_0` backup), K stays `q8_0` | **done & deployed (`0150`, 2026-12-29, owner OK):** Colab 32k+98k QA **95/96** (0 regressions; keep KV Hadamard rotation ON); 2x K40 `-c 409600` (`KG_KV_HOST=1`): **`-1.0 GiB` pinned RAM** (`4250 -> 3250 MiB`), **`+31.2 %` hot VRAM slots** (`56,952 -> 74,748`/layer), 40-prompt `draftlog` **`85.79` vs `85.56 t/s`**, 380k 3-depth needles **3/3**, `BIG=2 NMAX=2 CTV=q4_0 fulltest.sh` **17/17 PASS** (`pp4096 476.39`, 380k `381 t/s` -> `65.7 t/s`, `11978 MiB`, `76 C`); `-ctv q8_0` remains 100 % bit-identical to `0149` |
| A12 / **C2** `gate/up` layers 0-23 `IQ4_XS` -> **`Q4_0 b64` (GPTQ)** (4.25 bpw, no extra VRAM) | **done & deployed (`0160`, 2026-12-30, owner's yes):** Colab 2b passed, patch 0160, full test 17/17, 81.8 -> 84.6 t/s, JSON and tool calls equal (RESULTS) |
| **C2+** `gate/up` layers 24-39 `Q4_K` -> `Q4_0 b64` (GPTQ) | **closed 2026-12-31: FAIL.** KLD worse with all 16 layers, JSON dNLL worse with the best four (RESULTS, step 2c). `Q4_K` stays. |
| A17 (`C4`) LaRoSA / TEAL: skip small `|SiLU(gate)*up|` activations | **closed (Colab L4, 2026-12-30):** 20 % exceeds `0.005` on JSON (`5.25` trimmed, `13.9` mean) and 20 % unstructured sparsity cannot speed up Kepler |
| A13 one cell list for both verify tokens | low: high risk, est. -0.5 ms at 95k |
| A14 delta net state in FP16 | low; est. -0.25 ms per token |
| Q4_K down experts in layers 32-39 | -268 MB over both cards (~+20k context, calculated), KLD +0.0016 (`research/2026-12-24-sensitivity-map.md`) |
| gate/up IQ4_XS -> Q4_K | ~-2 % ms per round, +237 MiB per card |

## Limits (per token, `-sm tensor -ts 50/50`)
- Weights read: 3.0 GB/token (`bench/ggbytes.py`): dense q8_0 1.86 GB, experts 0.57 (8 of 256), lm_head q6_K 0.42,
  f32 router 0.08, bf16 0.07. Per card ~1.7 GB (hc + router are mirrored).
- Read ceiling 260 GB/s per card (`bench/bw.cu`, ECC off) -> **~6.6 ms/token, ~150 t/s: physical bound**, unreachable.
- Kepler bound for 4-bit weights is the integer unpack, not DRAM: below ~6 bits time scales with the number of
  weights, not bytes. q8r runs at 190-215 GB/s, q4_K/iq4_xs MoE GEMV at 100-130 GB/s (~65 % of what the op mix allows).

## Checklist for the VBIOS (owner only, never done by a session)
Newer than the text below: raise the **core only**, keep GDDR5 at 3004 MHz (no VRAM temperature sensor, the K40m has 2 retired pages).

- [ ] **Tesla K40 VBIOS OC / UV** (Kepler BIOS Tweaker v1.27 + `nvflash`, **`-1.76..-2.06 ms/r` / `+8.4-10.0 %` decode -> `93-94 t/s`, `+11.9-14.2 %` prefill est.**; both K40s
      verified at full `875/3004 MHz` P0 under load):
      - **Own ROM per card & GK210/cc 3.7 no-op round-trip gate:** our `K40c` is **GK180/GK210 (`cc 3.7`, 128K regs, 112 KB smem,
        15 SMX)** while `K40m` is **GK110B (`cc 3.5`)**. NEVER cross-flash, NEVER use `--eraseeeprom`, `-4`, `-5`, `-6`, `iromflsh_ext`, or
        HP OEM BIOS. Put GPUs into P08 (`nvidia-smi -ac 324,324`) and take a **double backup (`nvflash --save` + `nvflash --entire`)** of BOTH cards first (preserving InfoROM & K40m's 2 retired pages). Open `k40c_orig.rom` in KBT v1.27 and save WITHOUT editing as `k40c_noop.rom`, then run **`cmp -l k40c_orig.rom k40c_noop.rom`** — **abort K40c VBIOS edit if even 1 byte differs!**
      - **Recovery prep before flashing:** add a GRUB fallback entry with `module_blacklist=nvidia,nvidia_drm,nvidia_uvm,nvidia_modeset,nouveau` so headless SSH recovery works even if a card misbehaves at boot.
      - **No published example of this exact plan** (checked 2026-12-26): kepler-on-steroids reached 1025 MHz with MSI Afterburner offsets on
        Windows, on a BIOS with +25 mV and 275 W; its ROM differs from the stock one only in voltage, power limit and checksum (compared byte by byte), and there are no test logs. 1025 MHz at the stock 925 mV
        is our own experiment: go up in small steps and check for wrong results (SDC), not only for crashes.
      - **Compare the PCI ID first** (`lspci -nn`): the ROMs in that repo are `10DE:1024`, board P2081 SKU 0206. Never flash a foreign ROM.
      - **InfoROM recovery restores the factory image and loses the list of retired pages** (HPE note in that repo); the K40m has 2. Keep the `--entire` image safe.
      - **UV/OC without voltage bump (700 W PSU safe):** keep P00 voltage in stock BC04 corridor (`925-950 mV`), raise
        GPC + SYS + XBAR + L2C clocks synchronously (`875 -> 950 -> 1000-1025 MHz`, up to `1050 MHz` if silicon permits)
        while keeping **GDDR5 fixed at `3004 MHz`** (`XBAR`/`L2C` track core ~0.90x). If `k40c_orig.rom` fails the KBT v1.27
        no-op `cmp -l` check, **flash K40m only** (`est. -1.20..-1.70 ms/r`, zero risk to the rare K40c).
      - **Power, thermal & 4-stage SDC verification:** 700 W PSU (`pp512` draws `210-222 W/card` stock -> cap VBIOS PL `<= 245 W`,
        runtime `nvidia-smi -pl 240`), keep **`T < 75 C`**, then pass all 4 stages at each clock step:
        (1) `gpu-burn` (FP64 + FP32), (2) `cuda_memtest` (stresses XBAR/L2C at higher core clock), (3) `det_test` / `mtpdet_test` / `fulltest.sh` bit-identical MD5 vs 875 MHz, (4) `nvidia-smi dmon` confirming `0` `SW Power Cap / HW Slowdown` and `0` Xid errors.
