# Plan: open work for Qwen4-35B-A3B on two K40s

Single-model project: anything that helps only this model is in scope. Numbers and negatives: RESULTS.md; patch log: DONE.md; how to check an idea: TOTEST.md;
all closed rows and the old queue: PLAN-OLD.md. Work through the list without asking between items (owner); push after each finished item. "est." = not measured.

## Status (2026-12-26, patches up to 0136)
- 77.3 t/s, 22.7 ms per round; prompts 473 t/s, a full 98k prompt 453 t/s, then 69-73 t/s; edits and copies 106-115 t/s; back to an 86k chat in 3 s.
- 0136 passed the full test (`bench/fulltest.sh`). Production still runs 0109, which can abort on a repeated prompt; the deployment waits for the owner's word.
- Where a round goes (profile of 0136, RESULTS): hyper-connection sites with the exchange 6.9 ms, experts 5.0, dense q8 5.4, delta net 1.9, draft head 1.7.

## A. No owner decision needed, in this order
| # | item | state |
|---|---|---|
| A34 | **two drafts per round again.** The retrained heads v3 and A1 were rejected at 24.2 against 32.5 ms per round (0105); now it is 22.7 against ~29.1, so both drafts have to be accepted in ~50 % of the rounds instead of ~67 %. The stock head stays out: ~35 % (0112) | measure v3 and A1 on 0136, always 2, `KG_MTP_P_NEXT` 0.75/0.85, and simulate an inertial EMA + hysteresis mode switch (hold >= 16 rounds) in `bench/mtpsim.py`. If 2 drafts pay, fuse router into `kepler_hc_site_q8r<3>` (est. -0.20 ms/3-tok round). No quality risk |
| A15 | **context of 256k**, then 400k (owner approved) | TOTEST "Context of 256k". Next: simulate direct-mapped (`58k` cells) vs 4-way set-associative pool-4 (`14.5k` pools) + pinned sinks on logged `ab241` cell lists, then 2b |
| A33 | new upstream base for the whole series | once, before A15 step 2c: 36 conflicts in 21 files on 2026-12-25 |
| A36 | bench ready-made KeplerAs SASS SGEMM (`kepleras`) on prompt shapes (`6144/4096/2048 x 1024 x 2048`) | est. -60..-95 of 2165 ms/1024 (+3-4.5 % prompts) and check K40c 19 % dip at 2048x2048; 1-2 h bench, stop < +8 % on K40m |
| A37 | fuse `gate + up + SwiGLU` in `kepler_mmid_gemm` (prompts) | est. -30..-60 ms/1024 (+1.5-3 % prompts), 64 gate + 64 up rows on one shared `Bs` tile in 24 KB smem; prototype in `bench/mm6/` |
| A35 | one level of Strassen-Winograd on the largest cuBLAS SGEMMs of prompts | revised est.: plain out-of-place likely loses (~294 MiB additions > 0.95 ms FLOP saving; ~15-25 ms ceiling even fused with q8 unpack); quick 30-min bench to confirm or close |
| A21 | `kepler_gemv_q8r_t2_multi` keeps the loop form that nvcc 11.8 compiled wrongly in 0109 | robustness only, no gain; the current build is bit-identical |
| A5 | expert dedup for 3 tokens | only if A34 makes 3-token rounds common |

Report for `research/2026-12-26-prompt.md` saved in `research/2026-12-26-report.md`; closed directions recorded in `research/closed-claims.md`.

## B. Owner's word needed
| item | state |
|---|---|
| Deployment of 0136 | back up 0109, `--spec-draft-n-ubatch 256`; optional `--cache-ram 512 --cache-disk DIR --cache-disk-max-size 20480` (the files are the chats in plain text) |
| VBIOS: core clock 875 -> 1000-1050 MHz, memory stays at 3004 | the largest single lever, est. +10-18 %; checklist below; owner only, very last |
| PCIe: MaxReadReq 4096, StreamMemOps | est. at most -0.05..-0.15 ms per round |
| CI in Jenkins without a GPU: `git am`, compile, spillgate, documented defaults against the code | TOTEST R9; change of the homelab |
| DFlash2 again with the upstream fixes, acceptance only, on Colab (A30) | TOTEST R7; the limit is now ~50 % for both drafts |

**Changes the quality:**
| item | state |
|---|---|
| A9 V cache in q5_0 or q4_0, K stays q8_0 | KLD + dNLL + 36 tasks (`bench/tasks.py`, 32k/98k) + unpack bench; exact est.: `q5_0` ~104 MiB/card (+21 % 256k slots), `q4_0` ~139 MiB/card (+31 % slots, cheaper unpack), -0.05..-0.15 ms/round, -30..-40 ms/1024 at 256k |
| A12 gate/up iq4_xs from BF16 in a sign + 3-bit codebook, or FWHT-256 + Q4_1 | quality of one converted group first, no kernel; est. -0.35..-0.6 ms per round |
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
      - **UV/OC without voltage bump (700 W PSU safe):** keep P00 voltage in stock BC04 corridor (`925-950 mV`), raise
        GPC + SYS + XBAR + L2C clocks synchronously (`875 -> 950 -> 1000-1025 MHz`, up to `1050 MHz` if silicon permits)
        while keeping **GDDR5 fixed at `3004 MHz`** (`XBAR`/`L2C` track core ~0.90x). If `k40c_orig.rom` shows any KBT
        v1.27 parsing anomaly, **flash K40m only** (`est. ~82-84 t/s`, zero risk to rare K40c).
      - **Power & thermal limits:** 700 W PSU (`pp512` draws `210-222 W/card` stock -> cap VBIOS PL `<= 245-250 W`,
        runtime `nvidia-smi -pl 240`), keep **`T < 70 C`**, verify zero `SW Power Cap / HW Slowdown` and byte-identical MD5.
