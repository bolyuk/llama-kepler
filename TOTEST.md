# Pending / to test (checked against RESULTS on 2026-12-24, state 0109)

Ideas that are not verified on the rig. A confirmed item moves to PLAN.md or DONE.md, numbers go to RESULTS.md. The order of work is in PLAN.md, "What is open";
this file says what the check is. New claims come in with the report for `research/2026-12-24-prompt.md`.

## Open
| idea | first check | risk, expected gain |
|---|---|---|
| **hc_post + norm in one kernel for prompts** (Q9-3) | microbench in the 1024-token shape, then pp4096 | none for quality; estimate -40..-60 ms per 1024 tokens (~2 %), less since 0101 |
| **one cell list for both verify tokens** (Q9-1) | KLD on 98k-depth text against two lists | changes the result; saves the second indexer pass, grows with depth |
| **experts as FWHT-256 + Q4_1** instead of IQ4_XS (v4) | KLD first: convert one group from BF16 (shards on the NAS), no kernel needed | quality unknown; one PRMT per weight instead of ~3. At best what q4_K gets (iq4_xs gate/up 4.2 -> ~2.1 instructions per weight, now 2.0 ms per round) minus the transform of x |
| GDN state in FP16 with stochastic rounding | long-text KLD | quality drift; ~-0.25 ms per token (estimate) |
| acceptance calibrator / entropy gate for temperature > 0 | offline simulator on logged (p, entropy, accepted) | low: refinements of the simple gate stay near +2 % (RESULTS), nothing for greedy |
| block verification for temperature > 0 | needs the true sampling distribution of the draft; check against the sketch lm_head | low |
| chunked WY delta net for prompts (arXiv 2412.06464) | share of the delta net in a pp1024 profile | estimate only, large work |
| LaRoSA / TEAL activation sparsity | KLD with plain top-k 10 / 20 / 30 % of the activations | probably fails like skipping weak experts did |

## Open, but a change of the system: owner's word needed
- **PCIe settings:** Max Read Request Size 4096, relaxed ordering, `pci=pcie_bus_perf`, StreamMemOps in the driver (PLAN stage 1). Never tried. A kernel reads host memory at ~4.6 GB/s and
  every exchange waits for such a read, so this is the cheapest untested idea for the ~10 us per exchange. Read the current values first (`lspci -vv`, needs root, changes nothing).
- VBIOS clocks and voltage (PLAN stage 1).
- Q4_K down experts in layers 32-39, or Q4_K gate/up in 0-23 (PLAN "What is open", `research/2026-12-24-sensitivity-map.md`).

## v6 claims (`research/2026-12-23-report-post-0091.md`, written against 0091)
Checked against our code and RESULTS on 2026-12-23. "Measure" = the named check comes before any kernel work.

| claim | our check | status |
|---|---|---|
| Q6-A smaller AllReduce wire for the prefill, -246 ms per 1024 tokens | right direction; the ceiling of half size is ~190 ms (RESULTS) | **done**: 0092, int16 +5.4 %; its claim that int8 per 32 values beats FP16 is refuted (KLD 0.0089 vs 0.0069) |
| Q9-2 MTP head only on the end of a long prompt | the head runs over the whole prompt in ubatches of 128; the draft never needs all of it | **works with the start kept**: first 1024 + last 4096 tokens, prompts -6.6 % time, same generation speed (RESULTS) |
| Q5-A union of the cell lists of neighbouring queries | its premise (75 % of the time is K/V decoding) does not fit our count: ~4.5-6 bytes of shared memory per FMA is the limit | **closed 2026-12-23**: 1.4 / 1.9 / 2.7, no gain (RESULTS) |
| Q4-A hot experts: decode once + SGEMM | the experts are skewed enough (59-67 % of the pairs in full tiles of 64), but cuBLAS is not faster than our kernel there | **closed**, RESULTS |
| Q9-4 hot experts in Q4_K (~47 MiB) | top 50 cover 76-82 % of the second half of the same text | at most ~1.5 % per round and two formats in one tensor: not planned |
| Q9-3 hc_post + norm in one prefill kernel, -40..-60 ms | plausible, estimate only; 0101 already made hc_post cheaper | **open**, first in PLAN "What is open" |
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
