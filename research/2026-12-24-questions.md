> Superseded by `2026-12-26-prompt.md`. Kept for the record: numbers and open questions here are old.

# Research questions, 2026-12-24 (state: patches 0001-0109)

For a deep-research run. Background: `BRIEF.md` (one page), numbers and negatives: `RESULTS.md`. Hardware: Tesla K40m (GK110B, cc 3.5) and K40c (cc 3.7),
CUDA 11.8, driver 470, PCIe Gen3 x8 each, no P2P. Model: Qwen4-35B-A3B hybrid (30 gated-delta-net + 10 sparse-attention layers, 40 layers, 256 experts, 8 used),
tensor split over both cards, one MTP draft. A round = 2-token verify + 1 draft = ~23.5 ms, ~74.4 t/s.

Rules for the answer: say for each claim whether it was measured on Kepler, on another GPU, or is an estimate; give the source; no idea from the
"tried and negative" list of BRIEF.md without a new angle.

## 1. Expert GEMV: bound by the number of instructions (largest gap, ~4.6 ms of a round)
- Measured: with all weights in the texture cache the kernels are only 5 % faster, so loads and latency do not matter. iq4_xs needs 14 PRMT-class + 8 PRMT + 8 FMA per 8 weights
  (3.5 instructions per weight at best, ~4.2 in the kernel), q4_K 1.4 integer operations + 1 FMA per weight plus the scales.
- Already done (0107): x in registers, raw prmt, common unpacking of the scales. Tried and slower: byte -> two weights through a texture or a table in shared memory.
- Q1.1: Fewer operations per weight for a 16-entry non-linear codebook of signed bytes on Kepler: a lossless re-coding of the nibbles that saves the select step (two 8-entry PRMT lookups +
  one select PRMT today)? SIMD video instructions (vadd4, vmin4, vabsdiff4) and their real throughput on GK110?
- Q1.2: One FMA for two or more narrow products when the activations are floats (double precision runs at 1/3 rate on the K40)?
- Q1.3: Which instruction pairs really dual-issue on GK110 (PRMT + FFMA, LOP + FFMA), what limits a mix at ~2.6 instructions per clock and SMX?

## 2. Cost of a third verify token
- A round cost 24.2 ms with one draft and 32.5 ms with two (0105): 8.3 ms per extra token, so the second draft needs p(both accepted) > ~0.67.
- Q2.1: What do MoE engines do so that the cost per extra token is lower, when the tokens share only 3-4 of 8 experts?
- Q2.2: Draft trees or "skip the draft after a low-confidence token" policies with a proven gain at 1-2 drafts and a verify that is this expensive?

## 3. KLD as a gate, noise floor
- Any tiny change in layer 0 gives KLD ~0.018-0.022 on chat text (amplified through expert selection), 0.0043 (median 0.0004) on another text.
- Q3.1: How do quantization papers for MoE models separate real damage from this chaotic part? Teacher-forced expert selection (routing fixed to the reference), KLD
  per layer with the reference input, paired replicates, median instead of mean?
- Q3.2: How many tokens / texts are needed to see a difference of 0.001 in KLD with such a floor?

## 4. Exchange between the cards inside a kernel
- 4096 floats each way through pinned host memory from inside a kernel: 9.7-10 us (data, fence, 4 flags, read), 5 us for 256 floats. Every hyper-connection site waits for it.
- Tried: the number of the exchange inside every float4 instead of flags (faster up to 1024 floats, slower at 4096), one flag per warp (-0.9 us), int8 / int16 / FP16 wire.
- Q4.1: Best known latency for ~16 KB each way between two PCIe GPUs without peer-to-peer, both kernels running? Does a write-combined or huge-page host buffer change
  what a Kepler card reaches when it reads (~4.6 GB/s here)? Request size and number of outstanding reads of `ld.global.cv`?

## 5. Context beyond 100k without losing speed
- 6.4 MiB per 1k tokens and card, VRAM is full at 102400. Sparse attention reads ~2051 selected cells per layer and token (544 bytes per cell, layer and card).
- Measured: 2 x 2051 cells zero copy from pinned RAM take 0.39 ms per layer with both cards at once (5.6 GB/s per card).
- Q5.1: How old are the cells that indexer-based sparse attention selects in long chats or code (share outside the newest 100k)? Known caching / tiering schemes?
- Q5.2: Published quality of q4 or mixed K/V formats for indexer-based sparse attention (keys and values apart)?

## 6. Launch overhead and one persistent kernel
- ~3.5 us per launch boundary, ~640 launches per round on the K40m. One kernel per hyper-connection site saved 1 %.
- Q6.1: Is there any working example of a persistent kernel for a whole transformer layer on a GPU without cooperative launch? How were register limits and
  the different grid shapes handled?
- Q6.2: Driver 470 settings that shorten the gap between captured-graph nodes on Kepler?

## 7. Prefill (~398 t/s at depth 0, 357 at 41-45k)
- A third of the time is cuBLAS SGEMM of dense weights stored as q8_0 and unpacked before.
- Q7.1: Best measured SGEMM of GK110 for [2048 x 256..2048] x [K x 512..1024] with the right matrix changing every time; hand-written kernels faster than cuBLAS 11.8?
