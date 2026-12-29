# Plan: open work for Qwen4-35B-A3B on two K40s

Single-model project: anything that helps only this model is in scope. Numbers and negatives: RESULTS.md; patch log: DONE.md; how to check an idea: TOTEST.md;
all closed rows and the old queue: PLAN-OLD.md. Work through the list without asking between items (owner); push after each finished item. "est." = not measured.

## Status (2026-12-29, patches up to 0150)
- `head_test` **78.0–79.5 t/s** (10-text mean **85.8–86.0 t/s** with head A1 & up to 2 drafts); prompts **476 t/s**; 98k prompt 453 t/s then **74.5 t/s**; 380k prompt **381 t/s** then **65.7–68.9 t/s**; edits and copies **107–115 t/s**; back to a 380k chat in 9 s.
- Production runs **0150** with 400k, **`K=q8_0, V=q4_0`** (`-1.0 GiB` host RAM, `+31 %` hot VRAM slots, `-23.5 %` disk chat cache), head A1, up to two drafts, chat cache on disk, merged CUDA graphs (`0148`), and 45/55 sharded QSA decode (`0149`) since 2026-12-29 (`BIG=2 NMAX=2 CTV=q4_0 bench/fulltest.sh` 17/17 PASS: `pp4096 476.39`, `decode 77.96`, 380k `381 t/s` -> `65.7 t/s`, edits `107.26`, `11978 MiB`, `76 C`).
- Where a round goes (profile of 0136, RESULTS): hyper-connection sites with the exchange 6.9 ms, experts 5.0, dense q8 5.4, delta net 1.9, draft head 1.7.

## A. No owner decision needed (lossless, all 2026-12-29 items done/closed)
| # | item | state |
|---|---|---|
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
| A21 | `kepler_gemv_q8r_t2_multi` keeps the loop form that nvcc 11.8 compiled wrongly in 0109 | robustness only, no gain; the current build is bit-identical |
| A5 | expert dedup for 2-3 tokens | **closed at `NMAX=2`** (2026-12-29): `smem`/`__ldg`/`kx8`/`half2` all slower; bit-exact register `kx_glu_pair<0,10>` (96 regs, 0 spills, `0110` I2F) tied E2E (`79.00` vs `79.10/79.15 t/s`, RESULTS) |

Report for `research/2026-12-26-prompt.md` saved in `research/2026-12-26-report.md`; 2026-12-29 audit saved in `research/2026-12-29-audit-qwen4-k40.pdf` and verified in `research/2026-12-29-audit-notes.md`; closed directions recorded in `research/closed-claims.md`.

## B. Owner's word needed
| item | state |
|---|---|
| VBIOS: core clock 875 -> 1000-1050 MHz, memory stays at 3004 | the largest single lever, est. +10-18 %; checklist below; owner only, very last. K40m alone: est. +4-6 % (`ab269`), the K40c is the limit then |
| PCIe: MaxReadReq 4096, StreamMemOps | **MaxReadReq=4096 closed (2026-12-29):** `77.78` vs `77.78 / 77.73 t/s` (0.00 ms delta, RESULTS) |
| CI in Jenkins without a GPU: `git am`, compile, spillgate, documented defaults against the code | TOTEST R9; change of the homelab |
| DFlash2 again with the upstream fixes (A30 / R7) | **closed (Colab L4, 2026-12-29):** `p12 = 48.9 %` (`45.9 %` at `n_draft=3`), trails `v3` `56.8 %` (`2.18` vs `2.36` tok/round; Russian `48 %` vs `72 %`). Next drafter option if ever wanted: 1-layer `K_train=1` MTP or EAGLE-3 (`[2,20,37]->3d->d`) |
| B-UD35 | **requantize the experts with the importance matrix of Unsloth Dynamic 3.5** (2026-12-28), same formats as now, so speed and VRAM stay. Prebuilt `SC117` GGUFs checked 2026-12-29: `UD-Q4_K_XL` (v3.5) = 23.37 GiB (OOM), `UD-Q4_K_M` & `UD-IQ4_XS` still v3.1, `UD-Q3_K_XL` has `48x IQ3_S` (slower on Kepler). Waits for the v3.5 imatrix (`47db5944…` is still v3.1). |

**Changes the quality:**
| item | state |
|---|---|
| **A44** Indexer `kpool` `F16 -> int8` (132 B vs 256 B) for 400k | **closed for speed (2026-12-29):** `bench_qsa_idx.cu` @ 380k `T=2` measured `INT8` `197.5 us` vs `F16` `184.6 us` (`-7 %` slower on Kepler due to `I2F`) |
| A9 V cache in `q4_0` (`q5_0` backup), K stays `q8_0` | **done & deployed (`0150`, 2026-12-29, owner OK):** Colab 32k+98k QA **95/96** (0 regressions; keep KV Hadamard rotation ON); 2x K40 `-c 409600` (`KG_KV_HOST=1`): **`-1.0 GiB` pinned RAM** (`4250 -> 3250 MiB`), **`+31.2 %` hot VRAM slots** (`56,952 -> 74,748`/layer), 40-prompt `draftlog` **`85.79` vs `85.56 t/s`**, 380k 3-depth needles **3/3**, `BIG=2 NMAX=2 CTV=q4_0 fulltest.sh` **17/17 PASS** (`pp4096 476.39`, 380k `381 t/s` -> `65.7 t/s`, `11978 MiB`, `76 C`); `-ctv q8_0` remains 100 % bit-identical to `0149` |
| A12 gate/up `iq4_xs` from BF16 in `FWHT-256 + Q4_0 (block 64)` or `Q4_1 (block 128)` (`sign + 3-bit` closed; `Q4_1 b64` does not fit, +192 MiB/card) | **closed (Colab L4, 2026-12-29):** worse KLD than `IQ4_XS` under both frozen and free routing (`Q4_0 b64` median `+0.09±0.02`, trimmed `+0.54±0.04`; `Q4_1 b128` `+0.12±0.03`, `+0.71±0.05` x1e-3) |
| A17 LaRoSA / TEAL: skip small activations of the experts | KLD first; probably fails like skipping weak experts did |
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

- [ ] **Tesla K40 VBIOS OC / UV** (Kepler BIOS Tweaker v1.27 + `nvflash`, +10-18 % estimated end-to-end; both K40s
      verified today at full `875/3004 MHz` P0 under load, ~53 C in tensor decode):
      - **Own ROM per card & GK180/cc 3.7 warning:** our `K40c` is a rare **GK180/GK210 (`cc 3.7`, 128K regs, 112 KB smem,
        15 SMX)** while `K40m` is **GK110B (`cc 3.5`)**. NEVER cross-flash, NEVER use `--eraseeeprom` or `-6`, NEVER use
        HP OEM BIOS. Open `k40c_orig.rom` in KBT v1.27 and verify all tables + checksum parse cleanly before modifying
        K40c (abort K40c VBIOS edit on any parsing anomaly!). Put GPUs into P08 (`nvidia-smi -ac 324,324`) before flashing.
      - **No published example of this exact plan** (checked 2026-12-26): kepler-on-steroids reached 1025 MHz with MSI Afterburner offsets on
        Windows, on a BIOS with +25 mV and 275 W; its ROM differs from the stock one only in voltage, power limit and checksum (compared byte by byte), and there are no test logs. 1025 MHz at the stock 925 mV
        is our own experiment: go up in small steps and check for wrong results, not only for crashes.
      - **Compare the PCI ID first** (`lspci -nn`): the ROMs in that repo are `10DE:1024`, board P2081 SKU 0206. Never flash a foreign ROM.
      - **InfoROM recovery restores the factory image and loses the list of retired pages** (HPE note in that repo); the K40m has 2. Save the InfoROM first.
      - **UV/OC without voltage bump (700 W PSU safe):** keep P00 voltage in stock BC04 corridor (`925-950 mV`), raise
        GPC + SYS + XBAR + L2C clocks synchronously (`875 -> 950 -> 1000-1025 MHz`, up to `1050 MHz` if silicon permits)
        while keeping **GDDR5 fixed at `3004 MHz`** (`XBAR`/`L2C` track core ~0.90x). If `k40c_orig.rom` shows any KBT
        v1.27 parsing anomaly, **flash K40m only** (at most ~82-84 t/s, est.: this needs nearly the whole lead of the K40c; zero risk to the rare K40c).
      - **Power & thermal limits:** 700 W PSU (`pp512` draws `210-222 W/card` stock -> cap VBIOS PL `<= 245-250 W`,
        runtime `nvidia-smi -pl 240`), keep **`T < 70 C`**, verify zero `SW Power Cap / HW Slowdown` and byte-identical MD5.
