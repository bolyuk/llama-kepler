# Claims of older reports and reviews, all checked or closed (moved out of TOTEST.md on 2026-12-26)
Numbers: RESULTS.md. "PLAN" here means PLAN-OLD.md.

## Closed by 2026-12-29 hardware tests & audit (`research/2026-12-29-audit-qwen4-k40.pdf`, `research/2026-12-29-audit-notes.md`)
| idea | why closed |
|---|---|
| `KG_AR_FMT=1` (FP16 AllReduce wire) at 400k `NMAX=2` | Measured (`rt_ab.sh`): 85.41 -> 83.11 t/s (-2.7 % slower), `head_test` 78.59 -> 76.23 (-3.0 %, acc 73.4 -> 72.3 %). Breaks `hc_site` F32 fusion. |
| `KG_GRAPH_MAX_INST=400` vs `200` at 400k `NMAX=2` | Measured (`rt_ab.sh`): 85.41 -> 85.56 t/s (+0.17 %, noise) for +123 MiB VRAM (11960 -> 12083). Keep 200. |
| Larger meta graph cache (`MAX_GRAPH_CACHE 6->12`) & `alloc_buffer` `n_stc_slots 2->12` | Measured (`ab_step12.sh`): `hits=3434, rebuilds=166, epoch_evict=0` identical in both; +49 MiB VRAM and -0.3 % (78.88 -> 78.67 t/s). Zero evictions occur today. |
| Expert dedup A5 (`smem`/`__ldg`/`kx8`/`half2` or register pair-dedup at `NMAX=2`) | `smem`/`__ldg` 1.5-2.25x slower (`q4_K down` 49 -> 110.5 us); `kx8` 1.5-2.3x slower; `half2` spills. Register `kx_glu_pair<0,10>` (96 regs, 0 spills, `0110` I2F, `rel 0.0e+00`) won -7.5/-15.8 % on synthetic `NT=3`, but tied E2E on `llama-server` (`base 79.00` vs `79.10/79.15 t/s`, identical hashes) due to ~15-20 % real overlap and 60 % 1-draft rounds. |
| `cuBLAS` K-split / padding on `2048x1024x2048` | Clean idle `cublas_diag.cu`: K40m 2.641 ms vs K40c 2.764 ms (4.6 % gap, not 19 %); `pad +16` and `2xN/2` split are slower. |
| `Sign + 3-bit LUT` codebook for 24 `iq4_xs` layers | Closed by 2026-12-29 audit: inferior quality/rate to `FWHT-256 + Q4_0 (b64)` / `Q4_1 (b128)`. |
| Unsloth Dynamic v3.5 prebuilt GGUFs (`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`) | GGUF headers checked 2026-12-29: `UD-Q4_K_XL` (v3.5) = 23.37 GiB (OOM on 2xK40); `UD-Q4_K_M` (`lm_head=Q8_0`) & `UD-IQ4_XS` are unchanged v3.1; `UD-Q3_K_XL` (v3.5) uses `48x IQ3_S` (no Kepler kernel, 3.91 insns/wt, slower than `IQ4_XS`). Requantize local BF16 once v3.5 imatrix is published (B-UD35). |
| `DFlash2` width 8, `conv1d+GDN`, `RetroInferV2`, naive `KV-prefetch` | Closed by 2026-12-29 audit (verify cost / no win / redundant with existing 4-way cell cache). |
| `A44`: Indexer `kpool` `F16 -> INT8` for speed | Measured (`bench_qsa_idx.cu`, 380k `T=2`): `INT8` (`132 B/key`) `197.5 us` vs `F16` `184.6 us` (`-7 %` slower on Kepler due to `I2F` throughput). |
| `R7`: `DFlash2` width 2-3 with upstream fixes (`6d44fea7e`, `e24105dc9`) | Measured (Colab L4, 24 prompts on our abliterated target): `p12 = 48.9 %` at `n_draft=2` (`45.9 %` at `n_draft=3`), trails `v3` 56.8 % (`2.18` vs `2.36` tok/round; Russian 48 % vs 72 %). |
| `A12`: `FWHT-256 + Q4_0 (b64)` / `Q4_1 (b128)` for 24 `iq4_xs` layers | Measured (Colab L4, frozen & free routing vs BF16): worse KLD than `IQ4_XS` (`Q4_0 b64` median `+0.09±0.02`, trimmed `+0.54±0.04`; `Q4_1 b128` `+0.12±0.03`, `+0.71±0.05` x1e-3). |
| Single `Tesla K80` or `K80 + K40` on 36-bit Ivy Bridge rig | Measured (2026-12-29, `0149`, ECC OFF): 1x K80 (`193.6 GB/s`, 26 SMX, `PIX` P2P) hits `69.31 t/s` (`head_test p1`) and `254.9 t/s` (`pp512`), clearly behind 2x K40 (`83.08 t/s` / `474 t/s`). Also consumes all `48 GiB` of 64-bit BAR space above `16 GiB` (requires `mem=16G`), making `K80 + K40` physically unmappable on a 36-bit (64 GiB) CPU. |
| Upstream `#36036` `dsv4_hc_pre_vec` (`float4`) & PCIe `MaxReadReq=4096` | Measured (2026-12-29, `0150`): `dsv4_hc_pre_vec` neutral (`476.18` vs `477.21 t/s` pp4096; Qwen4 uses fused `affine` F32); `MaxReadReq=4096` (`setpci`) gave `0.00 t/s` delta (`77.78` vs `77.78/77.73 t/s`). |
| Colab A100 MTP pilot: `A1 (K=1, KL/LK)`, `A2 (K=2, 1/0.25)`, `B (EAGLE-3 h2+h20+h37, 6144->2048)` | Measured (Colab A100, 2026-12-30, 245k on-policy corpus, 120 + 48 prompts, T=0 & T=0.6): `A1` `p1 = 81.4 %` = untuned stock `81.3 %` (saturated, LK neutral, `2.184 tok/r`); `A2` `2.365 tok/r`; `B` `2.351 tok/r`; Unsloth head `2.343 tok/r` — all trail already-deployed working **`headA1` (`2.397 tok/r`, `p12 = 59.6 %`)**. |
| `IQ4_XS -> q8r` hot-expert repacking in `130-200 MiB` VRAM | Closed by post-0151 research (2026-12-29): 2.00x byte barrier (`1088` vs `544 KiB`/exp -> <= 185/12,288 experts), flat Zipf (`alpha ~ 0.86-0.93`), low cross-domain Jaccard (`0.032-0.085`) -> `< 0.15 ms/r` static, `+0.05..+0.10 ms/r` slower in LRU, steals 37k-50k KV slots. |
| `K=0` skip before `blk.40`, lossless cold-KV compression (`KVTC`/`CacheGen`/`PanoSpec`), cross-layer QSA indexer inheritance | Closed by post-0151 research (2026-12-29): `K=0` break-even `p1 < 31.98 %` (`ab181 <= +0.15 %`); Hadamard `q8/q4` KV already near max entropy; 3 intervening GDN layers break cross-layer indexer recall. |
| `A49`: `0x4B000000` (`PRMT+FADD`) for `Q4_K`/`Q5_K` MoE experts + 8-byte smem banks | Measured (2026-12-30, `bench_a49_fast.cu`, cold I-cache, K40m & K40c): `Q4_K`/`Q5_K` weights already use `KG_NIB2F` (`PRMT`); shifting the 4 `I2F` scales onto saturated `PRMT` slowed K40m `Q4_K GLU` by `+6.1/+6.2 %` (`+4.10/+5.92 us`); best hybrid ceiling `<= 0.03-0.05 ms/r`; 8B smem banks neutral. |
| `A46`: HISA 2-level F16 QSA indexer & Canopy exact lossless UB at 400k | Measured (2026-12-30, `eval_a46.cpp` on 101,189 real 405k pools across 10 layers): HISA `B=16` recall `84.86 %` (`@8k`) / `93.89 %` (`@16k`), `B=8` `90.62 %` (RoPE destroys spatial locality); Canopy `[min,max]` exact lossless UB lets `100.00 %` of super-pools survive (`0.00 %` pruned); 1-bit `86.25 %`; 2-bit Lloyd `@8k` `99.71 %` (lossy, `+36 MiB/card` VRAM for `<= 0.5 ms/r` post-`0149`). |
| `A47`: ECHO intra-layer UVA prefetch at 400k | Measured (2026-12-30, 405k `KT_STAT` + `slotsim_a47` at `62,144` slots/layer): part 1 (`2-bit age>>freq + sink pin`) already landed in `0152` (`0` sink evictions, `463.3` vs `463.4` LRU); total `kt_fill` across all 10 layers is only `0.55 ms/round` (`0.50` @ `nq=2`, `0.60` @ `nq=3`), leaving `<= 0.25 ms/r` ceiling (< `0.4 ms/r` gate). |

## Closed by 2026-12-26 deep research (post-0136, `research/2026-12-26-report.md`) — do not reopen
| idea | why closed |
|---|---|
| Linux software OC > 875 MHz on Tesla K40 (driver 470, no VBIOS flash) | `nvidia-smi -ac`/`-lgc` are bounded by VBIOS table (875 MHz max); `nvmlDeviceSetGpcClkVfOffset` is unsupported on 470/Kepler; Coolbits needs an X server; without a monitor it takes a hack (Dettmers never got it to run). **Nothing found, not proven impossible; not tested on our cards.** Offsets on a K40 are published for Windows only (MSI Afterburner). |
| Algebraic HC reformulation reducing `hc_down`/`hc_up` matrix passes | Qwen4 HC has group RMSNorm, SiLU/sigmoid, and an attention/GDN/MoE sublayer between `hc_pre` and `hc_post`, preventing linear collapse (unlike DeepSeek 4x4 Sinkhorn mHC). Memory-traffic fusion is already done in 0105/0109/0115. |
| 2D / 1.5D tensor parallel or exact AllReduce overlap at `P = 2`, batch 1-2 | 2D/1.5D TP requires >= 4 GPUs and degenerates to 1D at `P = 2`; `AllGather` cannot replace `AllReduce` on row-parallel outputs before RMSNorm; FlashOverlap/NanoFlow/AsyncTP need independent request nanobatches or large GEMMs. 2-token SP inside `hc_site` saves ~2.7 us AR + ~8-12 us compute but adds +7.4 us AllGather + ~2 us barrier (`0..-0.15 ms/round` ceiling, high regression risk like `hcsplit.cu`). |
| Out-of-place 1-level Strassen SGEMM on `6144/2048 x 1024 x 2048` | 15 quarter-matrix FP32 additions move ~294 MiB (~1.1-1.5 ms at 200 GB/s), exceeding the 0.95 ms ideal 1/8 FLOP saving on `6144x1024x2048` (plus lower cuBLAS efficiency at `N = 512`). Only A35 30-min bench left to confirm or close. |

## Corrections to the 2026-12-26 report (checked against the repo and its sources the same day; recalculated, nothing run on the rig)
| claim of the report | what the check says |
|---|---|
| 1000-1025 MHz by VBIOS at 925 mV is backed by kepler-on-steroids | that repo: +25 mV, 275 W, clocks by MSI Afterburner on Windows, clock table of the BIOS unchanged, no logs |
| no data on a K40c in the BIOS tools | the ROMs of that repo are `10DE:1024` (P2081 SKU 0206); compare with our cards. Its card is cc 3.5, ours reports 3.7 |
| switch to one draft at `EMA(p12) < 0.46`, back at `EMA(p1) > 0.88` | below the break-even for every kind of text: `p12 > 0.28 x (1 + p1)`, see TOTEST A34 |
| EMA with hysteresis is a new idea | `bench/mtpsim.py` has had it since 2026-12-23 |
| 4-way cache saves 0.5-1.5 ms per round | ~0.1 ms (est.) |
| fused gate + up + SwiGLU: -30..-60 ms, no second gather of x | the gathers stay (4 blocks per tile either way); at best -10..-25 ms |
| FWHT + Q4_1 with block 64 needs no extra VRAM | 4.5 bits per weight, +192 MiB per card |
| SASS SGEMM at 82-87 % of the peak on our shapes | 88 % is 12288^3; 48 % at 768^3; 12-16 % tile waste on our shapes |
| ChainTuned v3: second token 47.5 -> 69.5 % accepted | expected acceptance from the target's probabilities, not counted; the page does not say if it is conditional |
| TEAL +3.87 PPL on Qwen2.5-72B | +3.58 (7.45 against 3.87 dense, LaRoSA table 2) |
| arXiv 2609.11687 confirms Hadamard + uniform 4 bit | its abstract is about a randomized DCT |
| Fergus Finn: online EMA of the acceptance | only a suggestion there; the results are simulated, 1 against 2 drafts not compared |

Right in the report: the ~50 % break-even, the Strassen estimate, the K/V sizes for V in q5_0 / q4_0, the share of the peak of `kepler_mmid_gemm`, the DFlash2 numbers. Its other links were not opened.

## Closed by 2026-12-24 deep research (post-0109) — do not reopen
| idea | why closed |
|---|---|
| Lossless `iq4_xs` nibble recode removing `select` `PRMT` | Proven impossible by exhaustive search: `kvalues_iq4nl` has no constant pair diff/sum/XOR; exact-rounding polynomial needs deg 4 (costlier than 2x`PRMT`+`select`). Use lossy requant from BF16 (`sign + 3-bit LUT` above) instead. |
| GK110 SIMD video insns (`vadd4`, `vmin4`, `vabsdiff4`) | 32 ops/clk/SMX (3x slower than `LOP`/`PRMT`, 5x slower than `FFMA`), no `dp4a`/`vmad4`. |
| Packing 2 narrow products into one `FFMA` or `DFMA` (1/3 rate) | Mathematically inseparable with FP32 `x`; quantized `x_int` leaves only 3 bits in FP32 and `DFMA` (64/clk -> 128 muls/clk) is slower than plain `FFMA` (153-168/clk) at 2x accumulator regs. |
| Full-layer persistent megakernel on Kepler (no cooperative launch) | `K40m` (64K regs/SMX, 15 SMX): scheduler blocks cost >= 6.7 % SMX each, max-phase reg budget kills occupancy and blows cold I-cache (`0081`). Limit fusion to small reg-matched islands (e.g. `hc_site + router` <= 64 regs, <= 0.25 ms). |
| Hand-written SASS SGEMM for prefill (**writing one**; the bench of the ready-made KeplerAs kernels is open as A36) | `cuBLAS 11.8` already hits 3.34-3.75 TFLOPS (66-74 % peak) after `0099`/`0100`; CUDA C++ cannot beat it, and dual-ISA (`sm_35`+`sm_37`) SASS would save only ~5-6 % prefill / 0 ms decode for huge effort. |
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
| shape autotuner, sm_37 code, DFlash2 | closed for this model and these cards (RESULTS, PLAN 11 and 20); DFlash2: acceptance to be measured again, R7 |
| DFloat11 / NeuZip, W4A4 / q8_1 activations | rejected: our weights are not BF16; no dp4a on GK110 |

## Measured after the report of 2026-12-26
| item | result |
|---|---|
| A36 ready-made KeplerAs SGEMM | -12 % (192 x 192), +2.5..+4 % on the K40m only (128 x 128): closed (RESULTS) |
| A37 gate + up + SwiGLU in one prompt kernel | at most 15 of 2165 ms: closed (RESULTS) |

## LocalMaxxer 0.3.0 (github.com/LocalMaxxer/LocalMaxxer, commit 9e79fe7, MIT, Rust + Vulkan; code read on 2026-12-28, not run)
Claims Qwen4-35B-A3B at 100 t/s "chat" / 70 "agent", prompts at 240 t/s, on an 8 GB card with the other experts on the CPU.

| what makes it fast | for us |
|---|---|
| experts are swapped for ones that are already on the GPU: only the 5 best of 8 are fixed, the other 3 are chosen with a bonus of 0.2 x (max - min router logit) for resident experts (`route_biased`, `route1.comp`); only 2 of 8 fixed on tokens where the drafter is >= 92 % sure. On by default, not mentioned in the README, no quality numbers | changes the output, and all our experts are in VRAM: nothing to gain |
| weak experts (weight < 0.2, together <= 0.35) computed by the CPU are added 3 layers later (`hc_late.comp`), on by default | same |
| DFlash2 drafter of RadixArk, up to 8 tokens per round | 3-4 token rounds cost too much on Kepler; acceptance on our model stays open as R7 |
| number of drafts from the measured time per round and the measured acceptance per confidence level | our fixed limits (0137) were swept, the optimum is flat |
| drafts drawn from the draft distribution, accepted with p/q | measured at temperature 0.7: within the noise (`ab121.sh`) |
| draft head over the first 65536 tokens only | we have the sketch head |
| two kernel variants timed at start, the faster one is used | our kernels are fixed for two known cards |

Nothing to port. The speeds are the project's own; its table for other cards looks scaled by memory bandwidth ("tested on" names three machines).
