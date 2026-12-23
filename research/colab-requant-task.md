# Colab task: requantize the experts with fitting, and a sensitivity map

Written 2026-12-23 for the session that runs the Colab. **On hold.**
**Correction (same day): the production experts were quantized with an importance matrix** (`quantize.imatrix.file` = unsloth's, 632 entries), and the
source is known: repeating it with that matrix gives 99.8 % identical IQ4_XS blocks (`bench/exps-graft.cpp`). So variant (a) below is what we already
have for today's types; only new types and variant (b) are open. Q4_K with this matrix is measured on the rig first, no Colab needed.

Conditions to start: the MTP pilot has ended without a useful gain (it has), and the owner said go in that session. Budget: 197 units before the pilot, about 10-11 of them expected for the pilot.

## Why
The experts are 17.9 GiB of the 31 GB model and most of its remaining quantization error. A better fit in the same formats costs no speed and no memory. It pays in t/s only
through a trade that the better quality allows:

| step | per card | speed |
|---|---|---|
| gate/up of layers 0-23: IQ4_XS -> Q4_K | +237 MiB | -1.9 % ms per round (measured) |
| down of layers 24-39: Q5_K -> Q4_K | about -256 MiB (computed) | not measured, fewer bytes to read |

Together they fit into today's memory (12067 of 12206 MiB used at 100k). The second step costs quality today; a fit has to earn it back.

## What we have
- Originals: the BF16 safetensors (23 shards) of the same abliterated model the pilot runs on. Do not use another base model.
- Experts per layer: 256, gate and up [2048 -> 512], down [512 -> 2048]. In the safetensors gate and up are one tensor,
  `model.language_model.layers.N.mlp.experts.gate_up_proj`, [256, 1024, 2048], gate = first 512 rows.
- Formats in production:

| layers | gate, up | down |
|---|---|---|
| 0-23 | IQ4_XS | Q4_K |
| 24-39 | Q4_K | Q5_K |
| 40 (draft head) | Q5_K | Q5_K, leave alone |

- Reference numbers for gate/up of layers 0-23 against Q8_0 experts, 6 x 2048 tokens: IQ4_XS KLD 0.0198 +- 0.0007, plain
  Q4_K 0.0196 +- 0.0009. Relative squared weight error 0.0061 and 0.0054. So a 13 % smaller weight error did not show in the KLD:
  **judge by the KLD of the output, not by the weight error.**

## How to run it on an L4 (22.5 GiB VRAM, 53 GB RAM, ~200 GB disk; facts from the Colab session, 2026-12-23)
- The BF16 model (113.6 GB with the n-gram table) fits neither VRAM nor RAM. No end-to-end BF16 run is needed:
  - **Reference for every KLD = our GGUF with Q8_0 experts in all layers**, everything else unchanged, about 48 GB (computed), layers on the
    GPU as far as they fit, the rest on the CPU. Same method as our own expert test, so the numbers are comparable.
  - Make it by streaming the expert tensors from the safetensors, layer by layer (`bench/st_exps.py`, `bench/exps-graft.cpp`; both know only gate/up
    today, down has to be added). First check: requantizing Q4_K / IQ4_XS from the safetensors must be close to the blocks we ship (same
    relative squared error). If it is far off, the source is the wrong one: stop.
- Activations: from the quantized GGUF, new run; the pilot dumps do not contain them. The token ids of the pilot answers are good calibration text
  (1.24M tokens, code/en/ru, with thinking), the test answers (373k) are the held-out text.
- An expert sees about 8/256 of the tokens. 256k calibration tokens give ~8k per expert on average, far fewer for rare ones.
  Keep all sums for the importance matrix, and at most 4096 input vectors per expert for the learned rounding (one layer at a time).
- Quantizer: ggml through its C API (`ggml_quantize_chunk` with the importance vector), as in `exps-graft.cpp`; gguf-py has none for these types.

## Part 1: fitted experts, small first
1. Layers 0, 12 and 23, gate and up, target **Q4_K**, plus down of layers 24, 32 and 39, target **Q4_K**.
2. Two variants from the same activations: (a) importance matrix per expert (mean of squared inputs) with the normal ggml
   quantizer; (b) codes and scales fitted to the output error of the expert (AutoRound style: start from (a), then change codes and scales),
   with the result written into real Q4_K blocks, including their 6-bit scales and minima; needs an own block writer. Skip (b) if (a) already does it.
3. Experts that see few calibration tokens: fall back to the plain fit and report how many there were.
4. Calibration text: code, English and Russian, with and without thinking, in the chat template. **Not** wikitext-2 test,
   not Russian Wikipedia: those are in our test set. Keep a held-out part of your own.
5. Check on Colab: KLD of the whole model against the Q8_0-expert reference, all other experts Q8_0, only these tensors replaced: plain vs (a) vs (b), on held-out text,
   per language, with the standard error over chunks.
6. **Go on to all layers only if** the KLD added by these tensors drops by at least 20 % against the plain fit and the difference is
   larger than twice its standard error. Otherwise stop and report; that is a result too.

## Part 2: sensitivity map
For groups of layers (0-7, 8-15, 16-23, 24-31, 32-39), separately for gate/up and for down: KLD against the Q8_0-expert reference when only this
group is quantized, once as in production and once in the other format of {IQ4_XS, Q4_K, Q5_K}. Same held-out text everywhere.
Output: one table, `group, tensors, format, MiB, KLD, standard error`. It shows where bits can be taken away and where they are needed.
Part 2 can run first if that is cheaper: it needs no training and tells Part 1 which layers matter.

## What to deliver
- One raw file per tensor, `blk.N.ffn_{gate,up,down}_exps.<TYPE>.bin`: exactly the bytes of the GGUF tensor data (expert by expert,
  row by row, ggml block layout), and a `sha256` list. Sizes: IQ4_XS 142.6 MB, Q4_K 151.0 MB, Q5_K 184.5 MB per tensor.
- Check before sending: decode with gguf-py and compare the squared error with the one from your quantizer.
- The importance matrix as GGUF (`<tensor>.in_sum2`), so `bench/exps-graft.cpp` can use it here.
- Parts of at most 4 GB for the full set: the rig has 39 GB free and I graft layer by layer.
- The KLD tables, the calibration mix and the units used.

I then graft the tensors, measure the KLD on the real kernels (`bench/exps_kld.sh`), and measure speed and memory at 100k.

## Before starting
Give the owner an estimate in units for: part 2, part 1 with three layers, part 1 with all layers. Keep 20 % of the budget in reserve.
Save after every layer, so that a lost runtime does not cost the whole run.
