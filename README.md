# llama-kepler

llama.cpp on Tesla K40 / K80 (Kepler, driver 470, CUDA 11.8 toolkit): a **patch series** on top of a pinned
upstream commit, plus Kepler-specific kernels and the benchmark harness. Not a fork: rebase = re-apply `patches/`.

- `build.sh <src> [commit]` — clone/checkout, `git am patches/*`, configure + build (flags explained inside).
- `patches/` — `git format-patch` output from the `kepler` branch. Revert = drop a patch and rebuild.
- `bench/` — standalone kernels/benchmarks (`gemv_q4k.cu`, `bw.cu`), per-token op profiler (`prof.py`).
- `tools/gpu-watchdog.sh` — logs temp/power/clocks; stops all GPU jobs at 82 °C (SIGKILL after 10 s), restarts a hung llama-server; `gpu-watchdog-test.sh` checks its logic with stubs in an own PID namespace.
- `RESEARCH.md` — ideas from outside the repo (papers, other engines), ranked, with first steps; not measured yet.
- `RESULTS.md` — every measurement, baseline first. A kernel change only lands if it beats the baseline and
  passes `test-backend-ops` against the CPU backend.
