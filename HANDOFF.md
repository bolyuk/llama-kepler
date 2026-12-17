# Handoff (2026-12-17, end of a Claude session)

Rig 10.0.1.174 (user bolyuk0), tree /opt/llm/llama.cpp-master, HEAD 4c5a6a7 = patch 0055. Repo /opt/llm/llama-kepler.

## Running when handed over
- `/opt/llm/tmp/kqab.sh` -> `/opt/llm/tmp/kqab.log`: A/B of the uncommitted q6_K lm_head K-split kernel
  (`KG_Q6_KQ=0/1`): 6 prompts x 2 runs CLI MTP + llama-bench tg128 x 4. Ends with `DONE2`.
  Summarize: `grep -E "^==|speed|^[0-9a-f]{32}|tg128" /opt/llm/tmp/kqab.log`.

## Uncommitted on the rig (also saved as patches/wip-0056-q6K-lmhead-ksplit.diff)
- `kepler_gemv_q6_K_kq<NC,RPW,RB,MINB>` in kepler-gemv.cu + dispatch at the top of `case GGML_TYPE_Q6_K`
  (nb == 8, >= 65536 rows, 1 channel, NC 1..4; NC=1 only on cc 3.5). Warp q of a 4-warp CTA decodes blocks q and
  q+4 of each row (x quarter in registers: 20 regs per column), persistent CTAs, butterfly shuffle reduce, 4 warps
  summed in smem. bench/q6mc.cu (one card, 124160 x 2048), K40m / K40c us: NC=2 st2 2868 / 1915 -> 1880 / 1859;
  NC=3 mc 3602 / 2479 -> 2502 / 2446; NC=1 st 1552 / 1189 -> 1465 / 1505; read floor ~790. Now issue-bound
  (~6 instr per weight at NC=2).
- Quick A/B p1: 51.19 -> 52.74 t/s (+3.0 %), output byte-identical (md5 39d2ecda...).
- If the full A/B holds (md5 same or only rare argmax flips, tg not worse): commit as patch 0056 (commit script
  pattern: see /tmp/c55.sh on the rig), copy `git format-patch -1` into patches/, delete the wip diff, update
  PLAN item 9 (b done for lm_head; (a) q8r_mc still open) and RESULTS.

## Next in PLAN order
- Item 9 (a): `kepler_gemv_q8r_mc` (dense q8r with 3-4 columns, attn_qkv_gate 228 vs 91 us) - same idea may help:
  fewer x registers per lane / K split; measure with a bench like q6mc.cu first.
- Item 16 (graph cache per n_tokens) is the prerequisite for MTP n-max 2+.
- Then 4 (LL AllReduce), 5 (QSA decode rows kernel), 8 (draft head on one card).

## Conventions that bit before
- Build: `PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-bench llama-server llama-cli
  llama-speculative-simple -j 2` (sm_35 only, GGML_AVX OFF). llama INFO logs are hidden in these tools: debug with
  fprintf(stderr).
- CLI MTP check: `bench/mtprun.sh` (env assignments as args), byte identity via md5 of /tmp/mtp-<tag>.out.
  Server check: /opt/llm/tmp/srvhash.sh (content is empty - model writes reasoning - compare draft/accept counts).
- Kill rig processes by PID (a `pgrep -f` pattern can match your own ssh shell).
- Scripts containing backticks: write locally, scp, run (remote heredocs execute them).
- CUDA graph replay skips host code in kernels' launch paths: host-side state must be recorded at capture and
  replayed (see 0053 kgs_rec).
