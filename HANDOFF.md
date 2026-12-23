# Handoff (2026-12-23)

Read in this order: this file -> TOTEST.md (pending checks, nothing there is verified yet) -> PLAN.md (open work) ->
DONE.md / RESULTS.md (closed items, all numbers and negatives). Owner rule: work through the queue without asking
between items; push after each finished item; everything (negatives too) goes into RESULTS.md.

## Rig state
- gpu-rig 10.0.1.174, user bolyuk0. Since 2026-12-21: **Xeon E3-1220 v2 (AVX) + 16 GB RAM** (was Celeron G1610 + 4 GB).
  K40m (cc 3.5) CPU 00:01.0 PCIe Gen3 x16, K40c (cc 3.7, GK210) CPU 00:06.0 Gen2 x4. Driver 470.256.02, CUDA 11.8.
- Tree `/opt/llm/llama.cpp-master`, HEAD = patch 0087, clean; build-rig is built from it. The old q8r_exact
  WIP is dropped (negative), diff in `patches/wip-0071-q8r-exact.diff`.
- `sudo` asks for a password (owner's credential; not stored in this repo).
- **llama-server is a systemd unit** (`/etc/systemd/system/llama-server.service`, enabled, starts on boot, ~75 s to
  /health): frozen binaries in `/opt/llm/serve/bin` (`/opt/llm/serve/VERSION`), env adds `KG_Q8R_EXACT=0`, port 8080,
  alias `qwen4-35b-a3b`, `-c 40960 -np 1` (drop-in, below), MTP n-max 1. Holds ~11.6 GB VRAM per card -> **`sudo systemctl stop
  llama-server` before any benchmark**, start it again afterwards. Started 2026-12-22 23:30 for the owner to test. Frozen binaries = 0081 since 2026-12-22
  (previous ones in `/opt/llm/serve/bin.bak-20261222-0076`). Update = stop, copy
  `llama-server` + `lib*.so*` from build-rig/bin into /opt/llm/serve/bin, start.
- **Image input** since 2026-12-22 (owner asked): drop-in `/etc/systemd/system/llama-server.service.d/mmproj.conf` repeats the whole
  launch line (change both) + `--mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024`.
  The projector runs on the CPU, the cards have ~300 MiB left. 512x384: 11 s, 1024 tokens (1600x1200): 69 s before the answer. Text and
  MTP keep their speed (72.7 / 75.9 t/s). `libggml-cpu` in `serve/bin` is an AVX + F16C build of the same tree
  (`/opt/llm/tmp/build-cpuavx`), the build-rig one has no AVX; the old file is `/opt/llm/serve/libggml-cpu.so.1.2.0.sse-bak`.
  **A plain copy from build-rig overwrites it.**
- **Context 40960 since 2026-12-23** (same drop-in, 32k version in `/opt/llm/serve/mmproj.conf.bak-32k`) + `--no-reasoning-preserve`.
  38.5k-token prompt ok (159 t/s, 242 s), 58 t/s at that depth, 40 varied requests ok, 12107 of 12206 MiB at most: do not raise it
  before PLAN item 0.
- gpu-watchdog (82 C kill, 90 C / nvidia-smi failure power-off) and gpu-fan run as units.

## Baseline (0070 on the Xeon, 2026-12-21, `bench/hwab.sh`, log `/opt/llm/tmp/hwab.log`)
server MTP 64.65 t/s, server plain 54.87, CLI MTP 6-prompt mean 62.78 (p1 62.55, p2 67.22), tg128 53.57, pp512 256.

## State (2026-12-22, after 0081)
- The rig is in a case since 2026-12-22, blower tach is now fan1. 8 min of server load: K40m max 62 C, K40c 72-75 C, CPU 57 C,
  875 MHz throughout, 65.8 t/s. Log temperatures during long runs (`bench/heat.sh`, stops the load at 78 C).
- After power-on `llama-server` starts by itself (unit is enabled): stop it before benchmarks. The rig wakes by WoL.
- dense_i8 is closed (quality against BF16 dense weights, RESULTS). BF16 dense weights: `/opt/llm/models/qwen4/bf16/`, reference
  logits `/opt/llm/tmp/kld/ref-bf16.bin`, tools in `/opt/llm/tmp/i8r/`. All 23 BF16 shards are on the NAS, checksums ok.
- Q4_K gate/up experts: -2 % ms per round, made from BF16 (`Mix-q4k.gguf`), same KLD, fits at 32k only with 0076
  (~80 MiB left). v3 with 2 drafts is still 2.4-3.4 % behind on it: closed.
- The frozen server is 0081 since 2026-12-22 23:31 (owner asked for it; previous one in `/opt/llm/serve/bin.bak-20261222-0076`), Mix-33G,
  71.5 / 75.9 t/s in a first check with the unit's settings.

## Next, in order
0. **PLAN item 0: longer context** (owner, 2026-12-23): 88k reached with 0083-0087, flags `-c 90112 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0`.
   Item 0e (cell lists instead of the mask) is in test.
1. More kernels with cold instruction caches (RESULTS, 0081): GDN (`bench/cold3.cu`), AllReduce + hc_post + norm (`bench/arhc.cu`), hc_post
   split, ssm_conv_state, settings for 1 and 4 tokens. Benchmark with `bench/cold.cuh`. v3 with 2 drafts is 3.0 % behind after 0081.
2. BF16 items once the download is complete.
3. Then PLAN.md queue.

## Conventions that bit before
- Build: `PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-bench llama-server llama-cli
  llama-speculative-simple -j 2` (sm_35 only). GGML_AVX is OFF from the Celeron days; an AVX rebuild is a separate A/B.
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
  graph instead (see TOTEST.md, QSA gate).
