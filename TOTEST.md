# Pending / to test (checked against RESULTS on 2026-12-24, state 0109)

Ideas that are not verified on the rig. A confirmed item moves to PLAN.md or DONE.md, numbers go to RESULTS.md. The order of work is in PLAN.md, "What is open";
this file says what the check is. New claims come in with the report for `research/2026-12-24-prompt.md`.

## Open
| idea | first check | risk, expected gain |
|---|---|---|
| **MTP `blk.40` self-distillation strictly at `K_train = 1`** (2026-12-24 report #2; *SPEED* COLM'26 explains `v3`/`A1` flat `alpha1` via multi-step capacity trade-off) | Colab: 100K clean tokens from our abliterated Mix-33G (EN + RU + code + thinking, repeat-filtered), Top-10k KL + LK / Reverse-KL strictly on step `k = 1`, graft via `bench/mtp-tail.py`, `bench/head_test2.py` | low (0 C++ changes, 0 VRAM); estimate **-0.40..-0.90 ms/round** (`alpha1` 0.75 -> 0.78-0.82 -> ~76-78 t/s). Also run offline ablation of 3-layer input `[L2, L20, L37]` (EAGLE-3) on the same 100K tokens before touching C++ |
| **Fix 0098 draft-length switch penalty (+0.9..2.0 ms) + Cascade block hysteresis + `H_target` 0-draft skip before head** (report #3 + MobiInfer `allowed_k_mask` / `U(k)`) | **checked, true** (ab160, RESULTS): 6028 captures against 2063 without the limit, 73.35 -> 74.30 t/s; **selective graph caching checked, no gain** (ab170, RESULTS: a 3-token pass in only 6 % of the rounds); it was: (cache only hot widths `NC=2, 3`, run rare widths `NC=1, 4+` eagerly so VRAM stays ~160 graphs instead of +330 MiB across 4-5 widths) + discrete `allowed_k_mask` with `U(k) = (1 + sum S_j)/(1 + alpha*k)` (clean-room idea from MobiInfer). Also extend `kepler_hc_site_q8r` (`0105`, currently `ne[1] != 2 -> return 0`) to `NC = 3` (A4); offline sim of `H_target` threshold (`p1 < 0.36` before draft head saves 6.3 ms) on logged 24 prompts | low; estimate **-0.25..-0.55 ms/round** (and unlocks `n-max 2` beating `n-max 1` once `NC=3` `hc_site` + selective graph cache land) |
| **SAM (`0068`) precision guards + MTP preemption gate** (clean-room ideas from MobiInfer `speculative-ngram.h`; *do not copy code — non-commercial terms*) | Add 4 lightweight (<1 us) guards to `kg_sam_drafter`: (1) 8-slot rejected `(suffix_hash, first_tok)` TTL ring + exponential cooldown on 0-accept; (2) raise `n_min` at long ctx (`n_kv >= 8k/32k`); (3) `neural_hi_p_geo` gate comparing `RelTPS_ng(k)` vs live MTP `RelTPS_neural` so short suffix matches never preempt 85-95% MTP on code; (4) still try zero-cost SAM when adaptive controller skips MTP (`k=0`) | none for quality (lossless, 0 VRAM); cuts wasted verify passes on false SAM hits / long ctx and improves mixed code+prose+RAG |
| **Pre-`<think>` checkpoint in `llama-server` for 100% multi-turn prefix cache reuse** (clean-room idea from MobiInfer `server-common`/`server-context`) | For chat templates that strip `<think>` from history (Qwen4), record token offset right before trailing `<think>`, break prefill batch there to create a checkpoint, and prevent prompt-end checkpoint (1-4 tokens later) from evicting it | none for quality (0 extra VRAM beyond 1 existing checkpoint); eliminates full 32k-98k GDN re-prefill on multi-turn thinking chats (huge TTFT win in `llama-server`) |
| **Hybrid `3x PRMT + 1x I2F.S8/U8` pipe balancing** (load idle `32 ops/clk` CVT/SFU pipe alongside saturated `87 ops/clk` `PRMT` in `q8r`, `iq4_xs`, `q4_K/q5_K`) | 10 min test in `bench/opthr3.cu` (`3xPRMT + 1xI2F` vs `4xPRMT`, check `cuobjdump -sass` emits `I2F.F32.S8 R, R.Bx` without `BFE`), then `bench/px.cu` | none for quality (100 % bit-exact, 0 VRAM); estimate **-0.4..-0.9 ms/round** across `13.3 ms` of `q8r` + expert kernels |
| **Sparse V-dequant (`w < 1e-6`) + mixed KV `K=q8_0, V=q5_0` (or `V=q4_0+FWHT`)** (report #4; basalt Qwen4 `k8v5` ΔKLD `+0.00024` vs int8) | 15-line `__all_sync(p < 1e-6f)` skip in QSA `0093`/decode kernel on `q8_0`; paired KLD + ΔNLL + 98k needle for `-ctk q8_0 -ctv q5_0` | low (`V` is ~26x less sensitive than `K` on Qwen4); **-0.10..-0.20 ms/round** at 95k + faster `0093` prefill (`372 ms` on K40m) + **~121-125k context in VRAM** |
| **Producer-epilogue `host_staging` AR write + flag publish** (`wo` / `ssm_out` / `shexp_down` write posted PCIe to `host_staging` and last CTA publishes flags) | microbench hiding 3-5 us PCIe flight behind the 3.5 us launch boundary + `hc_site` prologue | none for quality (bit-exact); estimate **-0.25..-0.40 ms/round** |
| **Symmetric 16-level `sign + 3-bit LUT` codebook for 24 `iq4_xs` gate/up layers** (report #7; 1 `PRMT` lookup + sign bit, no `select`, no `x` rotation) or **FWHT-256 + Q4_1** | Colab: requantize one group (`gate/up 16-23`) from BF16 into `{+-m0..+-m7}` and `FWHT-256 + Q4_1`, measure paired median/99%-trimmed KLD + ΔNLL (frozen + free routing) before any CUDA kernel | quality risk (check ΔNLL per 2026-12-24 §6.3); **-0.35..-0.60 ms/round** at **0 MB** extra VRAM |
| **K40c `2048x2048` cuBLAS 11.8 anomaly** (`0099`: K40c 3.06 ms vs K40m 2.57 ms, 41 calls/ubatch) | 5 min `cublasGemmEx` `CUBLAS_GEMM_ALGO0..23` sweep in `bench/gemmshape.cpp` | none for quality; ~-20 ms per 1024 prompt tokens on K40c |
| **`cudaHostAllocWriteCombined` for AR exchange buffer** (report #5) | 5 min A/B in `bench/hc/arsmall.cu` (WB may still win via Xeon L3 snooping) | none; at most -0.05..-0.15 ms/round |
| **one cell list for both verify tokens** (Q9-1, report #10 — **deprioritized**) | KLD + ΔNLL on 98k-depth text + multi-turn needle; close immediately if above noise floor | **high quality risk**: token 1 loses 25-39 % of top-2050 cells (up to 50 % worst layer) and *SparseRepairer* shows inherited KV corruption; ceiling only -0.50..-0.63 ms at 95k (~0.1 ms short) |
| **HiSparse-style KV tiering for >128k** (90k tail + 10k LRU in VRAM, rest in pinned RAM + UVA/3:1-cadence async prefetch, report #8 + MobiInfer `qwen4-kv-streamer`) | log QSA selected-cell age histogram on 128k-200k chat/code and compute exact miss rate `\|D_t\| / 2050`; note Qwen4's 3:1 cadence (3 GDN layers = ~1-1.5 ms between FA layers) hides async PCIe prefetch of <=2048 selected 64-tok K/V blocks for the next FA layer | only if >125k context is needed; saves ~3.2-3.4 ms vs full RAM offload (>100k), 0 ms below 100k |
| GDN state in FP16 with stochastic rounding | long-text KLD | quality drift; ~-0.25 ms per token (estimate) |
| acceptance calibrator / entropy gate for temperature > 0 | offline simulator on logged (p, entropy, accepted) | low: refinements of the simple gate stay near +2 % (RESULTS), nothing for greedy |
| block verification for temperature > 0 | needs the true sampling distribution of the draft; check against the sketch lm_head | low |
| chunked WY delta net for prompts (arXiv 2412.06464) | share of the delta net in a pp1024 profile | estimate only, large work |
| LaRoSA / TEAL activation sparsity | KLD with plain top-k 10 / 20 / 30 % of the activations | probably fails like skipping weak experts did |

## Open, but a change of the system: owner's word needed
- **VBIOS clocks / voltage (highest single lever: -1.9..-2.8 ms/round -> ~81-85 t/s + 10-15 % prefill):** raise **core only** (`GPC/SYS/XBAR/L2C`: `875 -> 1000-1050 MHz`) within stock `925-950 mV`, `PL <= 240-250 W` (700 W PSU), and **keep GDDR5 at stock `3004 MHz`** (no VRAM temp sensor, K40m has 2 retired pages). Dump both ROMs first; verify `k40c_orig.rom` (`cc 3.7`) parses cleanly in KBT v1.27 before touching K40c; flash K40m first -> `vramtest.cu` + MD5 + `pp4096` watts. Never `--eraseeeprom` or `-6`.
- **PCIe settings, read on 2026-12-24** (`lspci -vv`, nothing changed): both cards MaxReadReq 512, relaxed ordering **already on**, ExtTag on, ASPM off; MaxPayload 256 on the K40m, 128 on the
  K40c because its root port 00:01.1 supports no more. So `pcie_bus_perf` and `pcie_aspm=off` change nothing; left are MaxReadReq 4096 and StreamMemOps. est. at most -0.05..-0.15 ms per round.
- Q4_K down experts in layers 32-39, or Q4_K gate/up in 0-23 (PLAN "What is open", `research/2026-12-24-sensitivity-map.md`).

## Closed by 2026-12-24 deep research (post-0109) — do not reopen
| idea | why closed |
|---|---|
| Lossless `iq4_xs` nibble recode removing `select` `PRMT` | Proven impossible by exhaustive search: `kvalues_iq4nl` has no constant pair diff/sum/XOR; exact-rounding polynomial needs deg 4 (costlier than 2x`PRMT`+`select`). Use lossy requant from BF16 (`sign + 3-bit LUT` above) instead. |
| GK110 SIMD video insns (`vadd4`, `vmin4`, `vabsdiff4`) | 32 ops/clk/SMX (3x slower than `LOP`/`PRMT`, 5x slower than `FFMA`), no `dp4a`/`vmad4`. |
| Packing 2 narrow products into one `FFMA` or `DFMA` (1/3 rate) | Mathematically inseparable with FP32 `x`; quantized `x_int` leaves only 3 bits in FP32 and `DFMA` (64/clk -> 128 muls/clk) is slower than plain `FFMA` (153-168/clk) at 2x accumulator regs. |
| Full-layer persistent megakernel on Kepler (no cooperative launch) | `K40m` (64K regs/SMX, 15 SMX): scheduler blocks cost >= 6.7 % SMX each, max-phase reg budget kills occupancy and blows cold I-cache (`0081`). Limit fusion to small reg-matched islands (e.g. `hc_site + router` <= 64 regs, <= 0.25 ms). |
| Hand-written SASS SGEMM for prefill | `cuBLAS 11.8` already hits 3.34-3.75 TFLOPS (66-74 % peak) after `0099`/`0100`; CUDA C++ cannot beat it, and dual-ISA (`sm_35`+`sm_37`) SASS would save only ~5-6 % prefill / 0 ms decode for huge effort. |
| Zero-shot Sync-Point Drop (skipping ARs) / DTP / Ladder Residual | Skipping AR before Qwen4's HC + MoE router desyncs top-8 expert selection across cards; DTP/Ladder require retraining. |
| Eval note (§6.1-6.3, *Displacement Is Not Direction* + `arXiv:2610.20826`) | Keep in mind for all future quant gates: KLD is `O(\|dz\|^2)` while `ΔNLL` has a first-order `O(\|dz\|)` directional term (explains `gate/up 32-39` KLD +0.0006 vs ΔNLL +0.0044); always log paired median + 99%-trimmed KLD + ΔNLL alongside a flipped-bit noise control. |

## v6 claims (`research/2026-12-23-report-post-0091.md`, written against 0091)
Checked against our code and RESULTS on 2026-12-23. "Measure" = the named check comes before any kernel work.

| claim | our check | status |
|---|---|---|
| Q6-A smaller AllReduce wire for the prefill, -246 ms per 1024 tokens | right direction; the ceiling of half size is ~190 ms (RESULTS) | **done**: 0092, int16 +5.4 %; its claim that int8 per 32 values beats FP16 is refuted (KLD 0.0089 vs 0.0069) |
| Q9-2 MTP head only on the end of a long prompt | the head runs over the whole prompt in ubatches of 128; the draft never needs all of it | **works with the start kept**: first 1024 + last 4096 tokens, prompts -6.6 % time, same generation speed (RESULTS) |
| Q5-A union of the cell lists of neighbouring queries | its premise (75 % of the time is K/V decoding) does not fit our count: ~4.5-6 bytes of shared memory per FMA is the limit | **closed 2026-12-23**: 1.4 / 1.9 / 2.7, no gain (RESULTS) |
| Q4-A hot experts: decode once + SGEMM | the experts are skewed enough (59-67 % of the pairs in full tiles of 64), but cuBLAS is not faster than our kernel there | **closed**, RESULTS |
| Q9-4 hot experts in Q4_K (~47 MiB) | top 50 cover 76-82 % of the second half of the same text | at most ~1.5 % per round and two formats in one tensor: not planned |
| Q9-3 hc_post + norm in one prefill kernel, -40..-60 ms | measured: -0.14 ms per call where the buffers allow it, 398.0 vs 399.1 t/s in the model | **closed**, neutral (ab159) |
| Q9-1 one cell list for all verify tokens | changes the result, needs a KLD run | **open** |
| Q9-5 integer divisions in hot kernels | found in hc_post of prompt batches | **done**, 0101, +4.0 % |
| Q8a GDRCopy with two relay threads | a half-size wire cut the AllReduce alone 29.4 -> 17.8 us and gave +0.3 % end to end on decode; also needs a kernel module | low priority |
| Q7 | low return | not planned |
| Q1, Q3, Q8b, Q8c | the report found nothing, same as we did | closed |

## From the code review of 2026-12-23 (another session, reading only)
| finding | status |
|---|---|
| prefilter off with grammars | **done**, 0096 |
| suffix window 32768 | **done**, 0097 |
| suffix drafts off with probabilistic drafting | true; probabilistic is within noise of greedy (RESULTS), left alone |
| `kg_ar_dt_exchange` waits without a limit; the watchdog sends SIGTERM only | **done** in the watchdog, 2026-12-23: SIGKILL after 10 s, hang detection over `/slots`. Tested with a frozen server: restarted. The wait itself is unchanged |
| does 0067 still need the reset of the graph cache on prefill | left in (2026-12-24): it is a correctness fix (garbage and wrong acceptance without it) and costs one graph capture per prompt |
| `KG_HC_FUSE_DEPS` back in, so texts do not depend on the memory layout there | left out (2026-12-24): neutral in speed, no wrong results without it |
| int16 wire turns NaN into 0 | **fixed**, 0104 |
| window of the draft head after a step back of more than 4096 tokens: it only has the first 1024 and the new ones | true from reading, left alone: the head then sees the first 1024 and the new tokens. Even 2048 instead of 4096 costs only 0.4 t/s (RESULTS), the state of the missing tokens would need a new prefill |
| gates used one 16k chunk of code | true; use code + prose + Russian and an error over chunks. Floor: 0.0043 mean, 0.00044 median on our mix2k text (RESULTS, "Noise floor") |
| no joint KLD of decode kernels, sketch and the rest of the production settings | **done** 2026-12-23: kernels at the noise floor, q8_0 K/V is the only measurable part (RESULTS) |
| head after suffix drafts: 5+ tokens to catch up on, no cached graph, ~8 ms | split into fours: no gain (RESULTS), closed |

## Closed items of the older reports (v4 of 2026-12-21, v5 of 2026-12-21)
| item | result |
|---|---|
| q8r_exact (old 0071) | negative, dropped |
| n-gram embedding resident in RAM | +0-2.5 % on new text only, RAM is needed elsewhere |
| texture unit for q8 decode; BC4 experts | 8-10 % slower; format rejected by driver 470 |
| expert dedup in the verify pass | ~0.6 % at best with x in registers, not integrated |
| tuned MTP heads (v3, Dec-7, A1), 2 drafts | 1 draft with the stock head stays fastest over all prompt types; 2 drafts pay on code without thinking only. Next attempt: PLAN item 26 |
| gate on the top-1 probability (`KG_MTP_P_NEXT`) | in the tree, opt-in |
| dense_i8, 5/6-bit dense | quality |
| 0x4B000000 decode for iq4_xs; pre-unpacked q4_K scales | no I2F there since 0021; 0107 unpacks four scales at once instead, no extra memory |
| time budget by hand | replaced by real profiles (kprof3 works again; last one after 0107) |
| hyper-connection bridge kernel | done as 0105 + 0109, ~+1.7 % together (the report expected more) |
| fewer launches around the sparse attention | neutral (`bench/qsa-glue.diff`) |
| IQ4_XS -> Q4_K for 24 gate/up layers | measured: ~-2 % ms per round, needs 237 MiB per card, owner decides |
| K/V in q8_0, `-ub 1024`, prefix cache over turns | done (0083, 0091 settings, RESULTS) |
| Xeon, both cards on Gen3 x8 | done 2026-12-21 / 2026-12-23 |
| shape autotuner, sm_37 code, DFlash2 | closed for this model and these cards (RESULTS, PLAN 11 and 20) |
| DFloat11 / NeuZip, W4A4 / q8_1 activations | rejected: our weights are not BF16; no dp4a on GK110 |

## Facts to keep
- Skipping the `cont` of the attention gate on the CUDA side is unsafe: gallocr reuses `Qcur_full` after it. Do it in the graph (sigmoid on the strided view; the unary + mul fusion has a 3-D strided path).
- Another memory layout can change texts:
  `hc_up + HC_PRE` fuse depending on where the output lies in memory (RESULTS, 0082). Test layout changes with `KG_HC_FUSE=0`.
  `bench/qsa-glue.diff` was not run again with it; it was neutral in speed anyway.
