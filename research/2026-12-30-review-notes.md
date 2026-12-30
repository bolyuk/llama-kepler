# Outside review of the repo at 0159, checked against code and measurements (2026-12-30)

The review only read the repo, it ran nothing. Its gains are estimates. "Checked" = compared with code, RESULTS or the build on the rig.

## Speed ideas
| idea | checked | verdict |
|---|---|---|
| **`gate/up` layers 24-39 from `Q4_K` to `Q4_0 b64` + GPTQ** | the two numbers are right: 67.6 / 96.1 us against 58.1 / 79.9 us (2 / 3 tokens) | **new and good: plan item C2+.** 16 layers give 0.15 / 0.26 ms per round and ~80 MiB per card. Needs a KLD test on Colab |
| `down` layers 0-23 from `Q4_K` to `Q4_0 b32` | no kernel and no measurement, -0.20..-0.35 ms is a guess | second step of C2+, microbenchmark first |
| 6-bit dense weights (`Q6_0 b64`) + GPTQ, "-2.0..-2.7 ms per round" | **contradicts our data:** the 6-bit kernel took 70.4 us, the 8-bit one 66.9 us (2 tokens), so fewer bytes did not make it faster; the quality missed the limit by a factor of 5 with plain rounding | not planned. Only a new kernel that wins a microbenchmark would reopen it |
| top-k threshold carried over from the last round (400k) | the whole top-k is ~0.8 ms per round for one card at 380k, before the split over two cards; the final selection stays | possible gain at most ~0.3 ms, not 0.35-0.50. Plan item A57, low |
| `{id, logit}` straight from the exact rescoring of the head | the full row really is written and read again | 0.1-0.2 ms at most. Below ~0.1 ms the server shows nothing (ab273). Low |
| limit of the second draft depends on the context depth | the limit 0.55 was tuned on short contexts only | **cheap: one variable, A/B at 380k.** Plan item A56 |
| `KG_KT_CHUNK_MAX` above 64 | 64 was the largest value tried | **cheap: one variable, A/B at 380k.** With A56 |
| images: keep the cuBLAS handle, copy weights while the card computes | the handle is destroyed after every image (0151); 150-350 ms is a guess | measure first. Plan item A58 |
| flat table in the suffix automaton | - | only when a long chat is switched, never measured. Low |
| broadcast load of the scales in `kx_glu_q40`, other unpacking for prompts | prompts did not get faster with cheaper unpacking (C2-K40) | the first one can be tried with C2+ |

## Risks and upkeep
| point | verdict |
|---|---|
| `KG_Q40B64` reads a file wrongly when it is set with normal weights | **right, fixed in 0160:** own tensor type, other builds refuse the file |
| `relink_simple` (0158) does not follow a chain of two views | right, no such graph today. Fix with the next change there |
| `ggml_cuda_has_2gpu_ar()` is global: a graph on one card would wait forever | right, only for a mixed setup we do not run. Fix with the next change there |
| `fulltest.sh` does not run `ktrace.py` / `kvrace.sh` | right. They need other builds, so they stay a separate rule: run them after every change of `kepler-kvtier.cu` |
| `fulltest.sh` passes `--no-mmproj-offload` together with `KG_MMPROJ_TIER=1` | harmless, `KG_MMPROJ_TIER=1` wins |
| `tools/spill-baseline.txt` is from 2026-12-23 | right, renewed with 0160 |
| README shows the 100k start line, TOTEST has a closed item | right, both fixed |
| `build.sh` does not switch AVX and F16C on | **wrong:** with `GGML_NATIVE=OFF` they are on by default, the cache of the build says `ON` for both |
| split `kepler-gemv.cu`, sort old scripts away, CI | fair. CI waits for the owner (plan, B) |
