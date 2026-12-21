# Handoff (2026-12-21, end of a Claude session)

Read in this order: this file -> TOTEST.md (pending checks, nothing there is verified yet) -> PLAN.md (open work) ->
DONE.md / RESULTS.md (closed items, all numbers and negatives). Owner rule: work through the queue without asking
between items; push after each finished item; everything (negatives too) goes into RESULTS.md.

## Rig state
- gpu-rig 10.0.1.174, user bolyuk0. Since 2026-12-21: **Xeon E3-1220 v2 (AVX) + 16 GB RAM** (was Celeron G1610 + 4 GB).
  K40m (cc 3.5) CPU 00:01.0 PCIe Gen3 x16, K40c (cc 3.7, GK210) CPU 00:06.0 Gen2 x4. Driver 470.256.02, CUDA 11.8.
- Tree `/opt/llm/llama.cpp-master`, HEAD `289ee59` (= patch 0070) **plus the uncommitted WIP 0071** (q8r_exact,
  `kepler-gemv.cu`, saved as `patches/wip-0071-q8r-exact.diff`). build-rig was built with it (default on).
- `sudo` asks for a password (owner's credential; not stored in this repo).
- **llama-server is a systemd unit** (`/etc/systemd/system/llama-server.service`, enabled, starts on boot, ~75 s to
  /health): frozen binaries in `/opt/llm/serve/bin` (`/opt/llm/serve/VERSION`), env adds `KG_Q8R_EXACT=0`, port 8080,
  alias `qwen4-35b-a3b`, `-c 32768 -np 1`, MTP n-max 1. Holds ~11.6 GB VRAM per card -> **`sudo systemctl stop
  llama-server` before any benchmark**, start it again afterwards. Currently stopped. Update = stop, copy
  `llama-server` + `lib*.so*` from build-rig/bin into /opt/llm/serve/bin, start.
- gpu-watchdog (82 C kill, 90 C / nvidia-smi failure power-off) and gpu-fan run as units.

## Baseline (0070 on the Xeon, 2026-12-21, `bench/hwab.sh`, log `/opt/llm/tmp/hwab.log`)
server MTP 64.65 t/s, server plain 54.87, CLI MTP 6-prompt mean 62.78 (p1 62.55, p2 67.22), tg128 53.57, pp512 256.
PLAN.md "Status" still shows the Celeron numbers - update it.

## Next, in order
1. Decide 0071 (q8r_exact): full A/B negative (-0.4..-0.9 %), see TOTEST.md. Optional per-kernel check with
   `tools/q8r-exact-mask.py`; otherwise commit with default off or drop, record the negative.
2. Cheap TOTEST checks: `bench/tmuq8.cu` (TMU int8 dequant exactness/throughput + BC4 availability on driver 470; build
   `nvcc -O3 -arch=sm_35 -o tmuq8 tmuq8.cu`, run `./tmuq8 0` and `./tmuq8 1`), scan the dense Q8_0 tensors for -128,
   PLE resident in RAM (`--no-mmap`, 10.7 GiB of 16 GB; owner asked, disk IO alerts) -> then the server unit.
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
