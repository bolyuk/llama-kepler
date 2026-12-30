# Handoff (2026-12-30)

Read in this order: this file -> TOTEST.md (pending checks, nothing there is verified yet) -> PLAN.md (open work) ->
DONE.md / RESULTS.md (closed items, all numbers and negatives). Owner rule: work through the queue without asking
between items; push after each finished item; everything (negatives too) goes into RESULTS.md.

## Rig state
- **Powered off cleanly on 2026-12-30 (`/run/aeon-power.hold` removed) with `llama-server.service` enabled on `0158` (`e498ef3`, `-ctv q4_0`, `KG_KV_SLOT_MIB=250`, `KG_MMPROJ_TIER=1`, deployed & live-verified).** `/opt/llm/llama.cpp-master` HEAD = `e498ef3` (patch `0158`, clean tree, built in `build-rig`).
- Saved diffs & benchmarks on rig in `/opt/llm/tmp/dedup/`: `a9-kv-vq4.diff`, `0150-cuda-mixed-KV-cache-K-q8_0-V-q4_0-for-Kepler-QSA-and.patch`, `a43-merged-graphs.diff`, `a42-qsa-shard.diff`, `bench_qsa_idx.cu`, `bench_topk_mb.cu`, `test_qsa_2gpu.cu`, `test_a5_i2f.cu`, `cublas_diag.cu`, `rt_ab.sh`, `ab_step12.sh`, `bench_a49_fast.cu`, `bench_a51.cu`, `bench_a52_2gpu.cu`, `eval_a46.cpp`, `slotsim_a47.cpp`, `sim_a48.py`.
- llama-server starts by itself at every boot (0158, 400k, `-ctv q4_0`, GPU-streamed `mmproj`): stop it before any test. The rig switches itself off after 20 min without use; `/run/aeon-power.hold` prevents that during tests, remove it afterwards.
- Production: **0158 since 2026-12-30** (`BIG=2 NMAX=2 CTV=q4_0 SLOT_MIB=250 MMTIER=1 bench/fulltest.sh` **17/17 PASS** in `31m24s`: `pp4096 469.32`, **`decode 82.41`** [was `77.28` in `0151`, `+5.13 t/s` / `+6.64 %` lossless], `turn 271 ms`, 380k prompt `374 t/s` then `64.7 t/s` [`68.57 t/s` steady], `cancel 1/1`, edits `106.40`, `30/30` images, `0` errors, `12074 MiB`, `76 C`; live `:8080` `512x384` prompt **`1.84 s`** / total **`2.80 s`**, `11933/11839 MiB`, `9153 MiB` RAM avail), context 400k, **`K=q8_0, V=q4_0`** (`-1.0 GiB` host RAM, `-23.5 %` disk cache size; keep KV Hadamard rotation ON), **GPU-streamed `mmproj-F16` (`KG_MMPROJ_TIER=1`, `KG_KV_SLOT_MIB=250`, `62,144` hot KV slots/layer)**, head A1, up to two drafts (`0153` post-draft2 abort-to-T2 gate), merged CUDA graphs (`0148`), 45/55 sharded QSA decode + 8B local-mirror merge (`0149`, `0155`), KV-tier write-allocate + parallel K+V fill + short deep-chat turn chunking (`0152`, `0156`), persistent `PRMT` `Q6_K` sketch rescore (`0154`), and `decode_cache` keep + meta relink (`0157`, `0158`): `KG_KV_HOST=1 KG_KV_SLOT_MIB=250 KG_MMPROJ_TIER=1`, `-c 409600 --cache-ram 512 --cache-disk /opt/llm/chat-cache --cache-disk-max-size 40960 --ctx-checkpoints 8 --reasoning-preserve`, `TimeoutStopSec=120`.
  Back to 0151: stop, `bin` <- `bin.bak-20261230-0151`, `VERSION` <- `VERSION.bak-20261230-0151`, start. Back to 0150 (CPU `mmproj`, `KG_KV_SLOT_MIB=300`): stop, `bin` <- `bin.bak-20261229-0150`, `VERSION` <- `VERSION.bak-20261229-0150`, drop-in <- `/opt/llm/serve/mmproj.conf.bak-20261229-0150`, daemon-reload, start. Back to 0149 (`-ctv q8_0` strictly lossless): `*-20261229-0149` (or flip `-ctv q4_0` -> `-ctv q8_0` in `mmproj.conf`). Back to 0147: `bin.bak-20261229-0147`. Back to 0144: `bin.bak-20261229-0144`.
- gpu-rig (address and login: not in this public repo). Since 2026-12-21: **Xeon E3-1220 v2 (AVX) + 16 GB RAM** (was Celeron G1610 + 4 GB).
  K40m (cc 3.5) CPU 00:01.0, K40c (reports cc 3.7, like GK210) CPU 00:01.1, both **PCIe Gen3 x8** since 2026-12-23 (before: x16 and Gen2 x4). Driver 470.256.02, CUDA 11.8.
- Tree `/opt/llm/llama.cpp-master`, HEAD = patch 0158 (`e498ef3`), also built in build-rig (check `git status` first, tests apply diffs there). The old q8r_exact
  WIP is dropped (negative), diff in `patches/wip-0071-q8r-exact.diff`.
- `sudo` asks for a password (owner's credential; not stored in this repo).
- **llama-server is a systemd unit** (`/etc/systemd/system/llama-server.service`, enabled, starts on boot, ~75 s to
  /health): frozen binaries in `/opt/llm/serve/bin` (`/opt/llm/serve/VERSION`), env adds `KG_Q8R_EXACT=0`, port 8080,
  alias `qwen4-35b-a3b`, `-c 409600 -np 1` (drop-in, below), MTP n-max 2. Holds ~11.6-12.1 GB VRAM per card -> **`sudo systemctl stop
  llama-server` before any benchmark**, start it again afterwards. Update = stop, copy
  `llama-server` + `lib*.so*` from build-rig/bin into /opt/llm/serve/bin, start.
- **Image input** since 2026-12-22, **GPU-streamed since 2026-12-29 (`0151`, `KG_MMPROJ_TIER=1`)**: drop-in `/etc/systemd/system/llama-server.service.d/mmproj.conf` repeats the whole
  launch line (change both) + `--mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --image-max-tokens 1024` (with `KG_MMPROJ_TIER=1`, `KG_KV_SLOT_MIB=250`, no `--no-mmproj-offload`).
  The projector weights (`857.6 MiB`) stay in pinned RAM and stream onto GPU reusing `kepler-kvtier`'s VRAM table: `512x384` in **`1.9-2.4 s`** (was 12.2 s on CPU, `5-6x`), `1600x1200` (996 tok) in **`6.9-8.0 s`** (was 69.8 s, `9-10x`). Text and MTP keep full speed (`77-86 t/s`). build-rig has AVX + F16C on since 2026-12-23, so a plain copy of its libraries is fine.
- **Context 102400 since 2026-12-23 05:50** (same drop-in) with `-ub 1024 --spec-draft-n-ubatch 256 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0`, frozen binaries
  0141 (kept backups: `bin.bak-20261227-0141` and `bin.bak-20261229-0144` with the drop-ins of the same name; older ones were deleted on 2026-12-29, rebuild them from the patches).
  98k-token prompt 215 s (456 t/s), then 72 t/s; 12065 of 12206 MiB at most, do not raise `-c`. F16 instead of q8_0 K/V fits up to about 60k (not measured since 0088).
- Back to a version before the head A1: build the tree at that patch, use the model `...-Mix-33G.gguf`. The model with the head A1 is `Qwen4-35B-A3B-abliterated-Mix-33G-headA1.gguf`; `tmp-Mix-head.gguf` is a link to it for the test scripts, do not delete the target.
- Deleted on 2026-12-29 (owner's yes): CUDA 10.2, the test models (Qwen3.5 4B / 9B, Gemma 12B), the draft heads v3 and v5, `Mix-q4k-im.gguf`, `q4mini-8L.gguf`, old test builds. Kept for a new quantization: `models/qwen4/bf16`, `/opt/llm/tmp/kld`.
- gpu-watchdog (82 C kill, 90 C / nvidia-smi failure power-off) and gpu-fan run as units. Since 2026-12-23 (owner's OK) the watchdog also sends SIGKILL to
  what survives SIGTERM for 10 s, takes every process that uses a card, and restarts llama-server.service when `/slots` gives no answer for 180 s with a
  busy card or 900 s otherwise. It does not watch servers on other ports. The address for its alerts is no longer in `tools/gpu-watchdog.sh`:
  **set `RELAY` in the unit before that file is installed again**, without it no alert is sent (the installed copy still has it). Source `tools/gpu-watchdog.sh`, old one `/usr/local/sbin/gpu-watchdog.sh.bak-20261223`.

## Numbers with the stock head and one draft (0136, 2026-12-26)
Server MTP 77.3 t/s, 22.7 ms per round (78.0 with the 16 candidates of before); a 98k prompt takes 217 s (452 t/s), then 69-73 t/s (depends on the text); at most 12092 of 12206 MiB with `--spec-draft-n-ubatch 256`, 72 C.

## Production numbers (0141, head A1, up to two drafts, 2026-12-26)
Server MTP 77.2 t/s on the six standard prompts, 85 on the mean of ten kinds of text; a 98k prompt 456 t/s, then 72.4 t/s; a turn of 15 new tokens 289 ms; at most 12065 of 12206 MiB, 76 C.

## Before (0109, 2026-12-24)
Server MTP 74.4 t/s, 23.5 ms per round (`bench/head_test.py`, 6 prompts); after a 98k prompt 68.9 t/s, that prompt 276 s; at most 12063 of 12206 MiB, 73 C.

## Old baseline (0070 on the Xeon, 2026-12-21, `bench/hwab.sh`, log `/opt/llm/tmp/hwab.log`)
server MTP 64.65 t/s, server plain 54.87, CLI MTP 6-prompt mean 62.78 (p1 62.55, p2 67.22), tg128 53.57, pp512 256.

## State (2026-12-22, after 0081)
- The rig is in a case since 2026-12-22, rebuilt 2026-12-23. K40m blower on board header FAN4 = sensor `fan5`, hub with 3 intake fans on FAN5,
  both on pwm1; full speed at 80 C (was 65). Under load K40m 69 C, K40c 71-74 C, at most 73 / 76 C in a 98k prompt, 875 MHz throughout. Log temperatures during long runs (`bench/heat.sh`, stops the load at 78 C).
- After power-on `llama-server` starts by itself (unit is enabled): stop it before benchmarks. The rig wakes by WoL.
- dense_i8 is closed (quality against BF16 dense weights, RESULTS). BF16 dense weights: `/opt/llm/models/qwen4/bf16/`, reference
  logits `/opt/llm/tmp/kld/ref-bf16.bin`, tools in `/opt/llm/tmp/i8r/`. All 23 BF16 shards are on the NAS, checksums ok.
- Q4_K gate/up experts: -2 % ms per round, made from BF16 (`Mix-q4k.gguf`), same KLD, fits at 32k only with 0076
  (~80 MiB left). v3 with 2 drafts is still 2.4-3.4 % behind on it: closed.

## Next, in order (handoff for next session)
1. **Top priority — `C2-K40` microbench gate (`COLAB-PLAN.md` Step 1, ~15-20 min on rig, 0 Colab units):**
   - Nightly Colab L4 (`2026-12-30`, `kepler_night_2026-12-30.zip`) proved **pure GPTQ `FWHT-256 + Q4_0 b64`** on `gate/up` layers 16-23 **strictly beats `IQ4_XS` in quality** (free routing median `2.192` vs `2.386`, trimmed `19.01` vs `19.94`, dNLL `-6.2 ± 2.7`; no QAT needed) at **`0 B` extra VRAM** (`136 B / 256 = 4.25 bpw`). `down` `Q5_K` -> 4-bit **CLOSED**; `C4` sparsity **CLOSED**; `C1` custom `imatrix` **DONE** (ties `IQ4_XS`); `C3` HC `r=160/128` **PARKED** (local distillation plateaus at `-27..30 %` KLD; needs full PyTorch end-to-end KL).
   - **First check before spending Colab units on all 24 layers:** boot rig, stop `llama-server`, write cold-I-cache `bench_q40b64.cu` comparing `kx_glu<IQ4_XS>` vs `kx_glu<FWHT-256 + Q4_0 b64>` (1 `PRMT/wt` `KG_NIB2F`, `0 I2F`, `0 dmin`, fused 8-step warp-shuffle FWHT-256 on `x`, `STACK:0 LOCAL:0`) on K40m & K40c (`NT=2/3`), plus quick `LUT b64` check.
   - **Same rig boot:** also run `A53` microbench (`kepler_hc_site_q8r<3>` 1024-thread block + shrinking `hc_site<2,2,true>` from `14.8 KB` toward `8-10 KB` cold I-cache).
2. **If `bench_q40b64.cu` confirms `>= 0.50 ms/round` across 24 layers (est. `-0.55..-0.95 ms/r` = `+2.0-3.5 t/s` decode + `+4-7 %` prefill):**
   - Run full 24-layer `gate_exps` + `up_exps` GPTQ (`FWHT-256 + Q4_0 b64`, scripts `g/fit.py` + `g/rq.py`) on Colab (~3 h L4 / ~45 min A100), verify full-model KLD/QA, then implement `kx_glu<Q4_0_b64>` + `kepler_mmid_gemm` + loader and pass `fulltest.sh` 17/17.
3. **Very last (owner only):** VBIOS Core OC (`875 -> 1000-1025 MHz`, GDDR5 `3004 MHz`, checklist in `PLAN.md`).
4. Compare KLD with the noise floor of the text (RESULTS, "Noise floor"): below ~0.005 a mean says nothing on our text; use the median too.

## Conventions that bit before
- Build: `PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-bench llama-server llama-cli
  llama-speculative-simple -j 2` (sm_35 only, AVX + F16C on).
- Never rebuild while an A/B runs on build-rig (libs are swapped under it).
- Each CLI run reloads the 31 GB model; RAM (16 GB) cannot cache it -> ~250 MB/s disk reads and a Grafana IO-pressure
  alert during long A/Bs. Prefer server-based A/Bs (one load per variant) where possible.
- Checks: CLI byte identity via md5 of `/tmp/mtp-<tag>.out` (`bench/mtprun.sh`); server via
  `/opt/llm/tmp/srvhash.sh` (content is empty - the model writes reasoning - compare draft/accept counts). Argmax-tie
  flips between kernel variants are normal; compare against the same build's other variant, not old references.
- llama INFO logs are hidden in these tools: debug with fprintf(stderr).
- Kill rig processes by PID (a `pgrep -f` pattern can match your own ssh shell). `setsid nohup` jobs survive ssh.
- Scripts containing backticks: write locally, scp, run (remote heredocs execute them).
- CUDA graph replay skips host code in launch paths: host-side state must be recorded at capture and replayed (0053).
- Skipping a graph node on the CUDA side is unsafe when its input's buffer is reused after it (gallocr): change the
  graph instead (see TOTEST.md, "Facts to keep").
