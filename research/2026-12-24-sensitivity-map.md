# Sensitivity of the expert groups to their format (Colab, 2026-12-24)

Measured by the second session (`collab | pc`) on a Colab L4 with upstream llama.cpp 59b716523 and its own tool; copied here as reported, not re-measured on the rig.
Speed was not measured.

- Reference = Mix-33G with Q8_0 experts in layers 0-39. 48 documents x 2048 tokens = 98,304 tokens, 16 documents each: code (Python stdlib, llama.cpp), English,
  Russian (oasst2 pairs, chat format). Two replicates per run (one for the full file and batch 512). KLD over the reference's top 40 tokens + one bin for the rest.
- **All values x1e-3.** +- = 1 SE over documents. mean = mean of the three languages.

## Paired: alternative minus production (raw KLD)
| group | change | MB | code | en | ru | mean | dNLL mean |
|---|---|---|---|---|---|---|---|
| gate/up 0-7 | IQ4_XS -> Q4_K | +134 | -0.44+-0.28 | -1.13+-0.59 | -0.98+-0.98 | -0.85+-0.38 | -1.30+-1.30 |
| gate/up 8-15 | IQ4_XS -> Q4_K | +134 | -0.56+-0.25 | -0.69+-0.44 | -1.18+-0.94 | -0.81+-0.35 | -0.29+-1.25 |
| gate/up 16-23 | IQ4_XS -> Q4_K | +134 | -0.86+-0.37 | -0.50+-0.40 | -1.13+-0.48 | -0.83+-0.31 | +1.09+-1.02 |
| gate/up 24-31 | Q4_K -> IQ4_XS | -134 | +0.58+-0.35 | +0.25+-0.26 | +0.39+-0.23 | +0.41+-0.17 | +2.03+-0.76 |
| gate/up 32-39 | Q4_K -> IQ4_XS | -134 | +0.69+-0.22 | +0.38+-0.09 | +0.86+-0.13 | +0.64+-0.09 | +4.36+-0.70 |
| down 0-7 | Q4_K -> IQ4_XS | -67 | +0.02+-0.29 | +0.87+-0.51 | +1.43+-0.80 | +0.77+-0.32 | +0.15+-0.95 |
| down 8-15 | Q4_K -> IQ4_XS | -67 | -0.01+-0.36 | +0.77+-0.91 | +0.21+-0.79 | +0.32+-0.37 | -1.11+-1.00 |
| down 16-23 | Q4_K -> IQ4_XS | -67 | +0.76+-0.26 | +0.43+-0.37 | +0.53+-0.30 | +0.57+-0.23 | +0.60+-0.92 |
| down 24-31 | Q5_K -> Q4_K | -268 | +3.52+-0.55 | +1.58+-0.25 | +2.69+-0.26 | +2.60+-0.21 | +0.05+-0.57 |
| down 32-39 | Q5_K -> Q4_K | -268 | +1.70+-0.25 | +0.97+-0.08 | +2.03+-0.13 | +1.57+-0.10 | +0.04+-0.42 |

## Per run
KLD minus the floor of the same depth, raw mean, median per token, same top 1. The first format of each pair is the production one.

| group | format | code / en / ru | mean | raw mean | median code / en / ru | top 1 % code / en / ru |
|---|---|---|---|---|---|---|
| gate/up 0-7 | IQ4_XS | 3.82 / 6.44 / 12.42 | 7.56+-0.73 | 29.44 | 0.717 / 3.705 / 7.175 | 97.0 / 94.9 / 92.4 |
| gate/up 0-7 | Q4_K | 3.38 / 5.31 / 11.44 | 6.71+-0.81 | 28.59 | 0.690 / 3.734 / 7.007 | 97.1 / 95.0 / 92.5 |
| gate/up 8-15 | IQ4_XS | 4.82 / 8.31 / 13.45 | 8.86+-0.86 | 22.99 | 0.592 / 3.364 / 5.698 | 97.2 / 95.5 / 93.3 |
| gate/up 8-15 | Q4_K | 4.26 / 7.62 / 12.26 | 8.05+-0.71 | 22.18 | 0.613 / 3.240 / 5.290 | 97.3 / 95.3 / 93.4 |
| gate/up 16-23 | IQ4_XS | 5.45 / 6.75 / 11.14 | 7.78+-0.44 | 14.31 | 0.486 / 2.335 / 3.354 | 97.6 / 96.2 / 94.8 |
| gate/up 16-23 | Q4_K | 4.59 / 6.25 / 10.01 | 6.95+-0.34 | 13.48 | 0.448 / 2.127 / 3.052 | 97.7 / 96.4 / 94.8 |
| gate/up 24-31 | Q4_K | 7.76 / 4.12 / 6.21 | 6.03+-0.43 | 7.93 | 0.279 / 1.002 / 1.388 | 97.9 / 97.4 / 96.6 |
| gate/up 24-31 | IQ4_XS | 8.34 / 4.37 / 6.61 | 6.44+-0.39 | 8.34 | 0.309 / 1.085 / 1.543 | 97.9 / 97.3 / 96.5 |
| gate/up 32-39 | Q4_K | 5.45 / 2.37 / 4.49 | 4.10+-0.30 | 4.64 | 0.171 / 0.595 / 1.222 | 98.3 / 98.0 / 97.2 |
| gate/up 32-39 | IQ4_XS | 6.14 / 2.74 / 5.35 | 4.75+-0.34 | 5.28 | 0.196 / 0.686 / 1.428 | 98.1 / 97.8 / 96.9 |
| down 0-7 | Q4_K | 3.40 / 4.98 / 10.61 | 6.33+-0.65 | 28.21 | 0.692 / 3.705 / 6.725 | 97.0 / 95.1 / 92.6 |
| down 0-7 | IQ4_XS | 3.42 / 5.86 / 12.04 | 7.10+-0.66 | 28.98 | 0.708 / 3.696 / 6.806 | 97.0 / 95.0 / 92.4 |
| down 8-15 | Q4_K | 4.00 / 5.99 / 10.13 | 6.70+-0.47 | 20.83 | 0.567 / 2.958 / 4.816 | 97.4 / 95.6 / 93.5 |
| down 8-15 | IQ4_XS | 3.99 / 6.75 / 10.33 | 7.03+-0.66 | 21.16 | 0.578 / 3.027 / 5.096 | 97.4 / 95.6 / 93.5 |
| down 16-23 | Q4_K | 3.63 / 4.82 / 8.17 | 5.54+-0.34 | 12.07 | 0.387 / 1.781 / 2.704 | 97.8 / 96.6 / 95.2 |
| down 16-23 | IQ4_XS | 4.39 / 5.25 / 8.69 | 6.11+-0.33 | 12.64 | 0.406 / 1.912 / 2.803 | 97.7 / 96.4 / 95.1 |
| down 24-31 | Q5_K | 2.35 / 1.48 / 2.12 | 1.98+-0.14 | 3.88 | 0.126 / 0.462 / 0.600 | 98.6 / 98.2 / 97.7 |
| down 24-31 | Q4_K | 5.87 / 3.06 / 4.81 | 4.58+-0.31 | 6.48 | 0.230 / 0.803 / 1.116 | 98.1 / 97.5 / 97.0 |
| down 32-39 | Q5_K | 0.93 / 0.59 / 1.04 | 0.85+-0.07 | 1.39 | 0.056 / 0.213 / 0.392 | 99.2 / 98.8 / 98.4 |
| down 32-39 | Q4_K | 2.63 / 1.56 / 3.06 | 2.42+-0.15 | 2.96 | 0.109 / 0.418 / 0.968 | 98.7 / 98.3 / 97.5 |
| **full production mix** | | 21.20 / 19.29 / 34.25 | 24.91+-1.39 | 46.79 | 1.514 / 7.355 / 12.816 | 95.7 / 93.4 / 90.6 |

- The worst 1 % of tokens carry 32-41 % of the KLD in every group run.
- Floor by depth (268 weights changed by the lowest bit), mean: layer 0 21.88, 8 14.13, 16 6.53, 24 1.90, 32 0.54. Batch 512 instead of 2048: 22.39, the same as the layer-0 floor.
- Method checks: storing the converted weights back against a real graft (down 24-39 Q5_K, paired) -0.06+-0.03; the production file as shipped against the full mix -0.04+-0.38.

## Reading
1. **Groups do not add up:** the ten production groups sum to 55.7, the full mix has 24.9. A new mix has to be measured as a whole.
2. KLD cost per 100 MB removed: gate/up 24-31 0.30, gate/up 32-39 0.48, **down 32-39 0.58**, down 24-31 0.97. Down 0-23: 0.5-1.2, not resolved (0.9-2.5 SE).
3. The two gate/up rows look cheapest by KLD, but NLL on the real text gets worse (32-39 +4.36+-0.70, 24-31 +2.03+-0.76), unexplained. Do not cut them without a test on our text.
4. More bits in gate/up 0-23 gain ~0.8 per group for 134 MB (2.2-2.7 SE), about what down 32-39 loses per MB: moving bits around is a wash. The current mix is close to balanced.
5. By mean KLD code is hit as hard as or harder than English from layer 24 up; by median per token prose is well above code.
6. Candidate if VRAM is needed (context) or as a small speed test: **down 32-39 Q5_K -> Q4_K**, -268 MB over both cards, KLD +0.0016. Costs quality, so the owner decides.
