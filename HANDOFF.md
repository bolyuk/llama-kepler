# Handoff (2026-12-22, end of a Claude session)

Read in this order: this file -> TOTEST.md (pending checks, nothing there is verified yet) -> PLAN.md (open work) ->
DONE.md / RESULTS.md (closed items, all numbers and negatives). Owner rule: work through the queue without asking
between items; push after each finished item; everything (negatives too) goes into RESULTS.md.

## Rig state
- gpu-rig 10.0.1.174, user bolyuk0. Since 2026-12-21: **Xeon E3-1220 v2 (AVX) + 16 GB RAM** (was Celeron G1610 + 4 GB).
  K40m (cc 3.5) CPU 00:01.0 PCIe Gen3 x16, K40c (cc 3.7, GK210) CPU 00:06.0 Gen2 x4. Driver 470.256.02, CUDA 11.8.
- Tree `/opt/llm/llama.cpp-master`, HEAD = patch 0074 **plus uncommitted `bench/fake-i8r.diff`** (quality test,
  off unless `KG_FAKE_I8R` is set). build-rig: the last build was killed half way, rebuild before any test. The old q8r_exact
  WIP is dropped (negative), diff in `patches/wip-0071-q8r-exact.diff`.
- `sudo` asks for a password (owner's credential; not stored in this repo).
- **llama-server is a systemd unit** (`/etc/systemd/system/llama-server.service`, enabled, starts on boot, ~75 s to
  /health): frozen binaries in `/opt/llm/serve/bin` (`/opt/llm/serve/VERSION`), env adds `KG_Q8R_EXACT=0`, port 8080,
  alias `qwen4-35b-a3b`, `-c 32768 -np 1`, MTP n-max 1. Holds ~11.6 GB VRAM per card -> **`sudo systemctl stop
  llama-server` before any benchmark**, start it again afterwards. Currently stopped. Frozen binaries = 0074 since 2026-12-22,
  checked by hand with the unit's settings (32k context, port 8099): 66.2 t/s, same outputs as build-rig
  (previous ones in `/opt/llm/serve/bin.bak-20261222`). Update = stop, copy
  `llama-server` + `lib*.so*` from build-rig/bin into /opt/llm/serve/bin, start.
- gpu-watchdog (82 C kill, 90 C / nvidia-smi failure power-off) and gpu-fan run as units.

## Baseline (0070 on the Xeon, 2026-12-21, `bench/hwab.sh`, log `/opt/llm/tmp/hwab.log`)
server MTP 64.65 t/s, server plain 54.87, CLI MTP 6-prompt mean 62.78 (p1 62.55, p2 67.22), tg128 53.57, pp512 256.

## Stopped here (2026-12-22, rig powered off by request of the owner)
- After power-on `llama-server` starts by itself (unit is enabled): stop it before benchmarks.
- Interrupted, no results: which dense matrices are sensitive to one scale per row. Rerun in /opt/llm/tmp/reuse (it rebuilds first):
  `bash i8r_kld.sh 100000:hc_ 100000:qkv_gate,ssm_out,attn_q.,attn_output 100000:shexp,attn_k.,attn_v.,beta_alpha 8:qkv_gate,ssm_out,attn_q.,attn_output`
- Then: a reference with BF16 dense weights (BF16 download on proliant), because the test only shows the distance to Q8_0.
  If the quality holds: dense_i8 kernels (~0.45 ms per round), then the v3 head with 2 drafts again (~0.8 ms short).

## Next, in order
1. Cheaper verify tokens (profile in RESULTS: 3rd token = 6.8 ms: dense 2.6, experts 2.4, AllReduce 1.0), then v3 again.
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
