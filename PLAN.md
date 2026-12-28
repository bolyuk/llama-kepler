# Plan: open work for Qwen4-35B-A3B on two K40s

Single-model project: anything that helps only this model is in scope. Numbers and negatives: RESULTS.md; patch log: DONE.md; how to check an idea: TOTEST.md;
all closed rows and the old queue: PLAN-OLD.md. Work through the list without asking between items (owner); push after each finished item. "est." = not measured.

## Status (2026-12-27, patches up to 0144)
- 77.3 t/s, 22.7 ms per round; prompts 473 t/s, a full 98k prompt 453 t/s, then 69-73 t/s; edits and copies 106-115 t/s; back to an 86k chat in 3 s.
- 0137 with the head A1 and up to two drafts: code, JSON, maths +4-9 %, prose -0.4..+2 %, but -2 % on the six standard prompts (RESULTS).
- Production runs 0144 with 400k, the head A1 and up to two drafts since 2026-12-27 (`BIG=2 bench/fulltest.sh` passed).
- Where a round goes (profile of 0136, RESULTS): hyper-connection sites with the exchange 6.9 ms, experts 5.0, dense q8 5.4, delta net 1.9, draft head 1.7.

## A. No owner decision needed, in this order
| # | item | state |
|---|---|---|
| A34 | **two drafts per round: done**, 0137 + 0139-0141, in production: 85 t/s on the mean of ten kinds of text | limits swept again, flat; a third draft token loses 4-5 %; the router inside `kepler_hc_site_q8r<3>` is neutral (RESULTS) |
| A15 | **contexts of 256k and 400k: done, 0142-0144** (full test at 400k with two drafts passed; 11 of 12 answers right at 385k; prompt of 380k at 379 t/s, then 62 t/s) | open: a second document at 385k to see whether the misread digit is chance |
| A38 | **chat cache on disk at 400k** with K/V in host RAM; needs the owner's yes for plain-text chats on the disk | today's log: ~55 min of re-reading after a switch of chats (one slot, `--cache-ram 0`), up to 786 s for 309k tokens |
| A39 | `--reasoning-preserve` and 16 checkpoints instead of 4 | log: after a new user message the thinking of the last turn is cut from the prompt, all 4 checkpoints are newer than the cut, everything is read again (82k tokens: 184 s). ~25 min in one day. Waits for the owner's yes |
| A40 | upstream #35898 (2026-12-28): save the outgoing chat also when two chats share a long beginning | 75 lines, belongs to A38 |
| A41 | upstream #36042: nvcc <= 12.6 drops `#pragma unroll` after a discarded `if constexpr` | 10 places, among them `fattn-tile.cuh` and `mmvf.cu`, which we use with 11.8; one build, one A/B |
| A33 | new upstream base for the whole series | **not worth it now** (448 commits checked, 2026-12-28): the CUDA speed-ups are for newer cards or for kernels we replaced; take single changes (A40, A41). 36 conflicts in 21 files on 2026-12-25 |
| A35 | one level of Strassen-Winograd on the largest cuBLAS SGEMMs of prompts | **closed**: the seven products alone take 6-43 % longer than the whole one (RESULTS) |
| A21 | `kepler_gemv_q8r_t2_multi` keeps the loop form that nvcc 11.8 compiled wrongly in 0109 | robustness only, no gain; the current build is bit-identical |
| A5 | expert dedup for 3 tokens | **parked**: a third of the expert reads are repeats (16 different of 24), but the kernel for 2 tokens lost 3 % to registers and x (RESULTS) |

Report for `research/2026-12-26-prompt.md` saved in `research/2026-12-26-report.md`; closed directions recorded in `research/closed-claims.md`.
The report was checked against the repo and its sources on 2026-12-26: corrections in `research/closed-claims.md`, its own ranking is outdated.

## B. Owner's word needed
| item | state |
|---|---|
| Optional for the server: `--cache-ram 512 --cache-disk DIR --cache-disk-max-size 20480` | the files are the chats in plain text |
| VBIOS: core clock 875 -> 1000-1050 MHz, memory stays at 3004 | the largest single lever, est. +10-18 %; checklist below; owner only, very last |
| PCIe: MaxReadReq 4096, StreamMemOps | est. at most -0.05..-0.15 ms per round |
| CI in Jenkins without a GPU: `git am`, compile, spillgate, documented defaults against the code | TOTEST R9; change of the homelab |
| DFlash2 again with the upstream fixes, acceptance only, on Colab (A30) | TOTEST R7; the limit is now ~50 % for both drafts |
| B-UD35 | **requantize the experts with the importance matrix of Unsloth Dynamic 3.5** (2026-12-28), same formats as now, so speed and VRAM stay. Waits for the matrix: the file in their repo is still the old one (sha256 `47db5944…`). `bench/ud35cmp.py` shows what 3.5 changed; est. KLD to BF16 -5..-10 % (read from their chart, 3.1 -> 3.5 at Q3_K_XL: ~0.017 -> 0.0158); below what our own 6 x 2048 test can tell apart |

**Changes the quality:**
| item | state |
|---|---|
| A9 V cache in q5_0 or q4_0, K stays q8_0 | KLD + dNLL + 36 tasks (`bench/tasks.py`, 32k/98k) + unpack bench; exact est.: `q5_0` ~104 MiB/card (+21 % 256k slots), `q4_0` ~139 MiB/card (+31 % slots, cheaper unpack), -0.05..-0.15 ms/round, -30..-40 ms/1024 at 256k |
| A12 gate/up iq4_xs from BF16 in a sign + 3-bit codebook, or FWHT-256 + Q4_0 (block 64) / Q4_1 (block 128); Q4_1 with block 64 does not fit (+192 MiB per card) | quality of one converted group first, no kernel; est. -0.35..-0.6 ms per round |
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
