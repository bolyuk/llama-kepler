#!/bin/bash
# Build llama.cpp for Kepler (K40/K80) from a pinned upstream commit + patches/.
# Usage: build.sh <src-dir> [upstream-commit]
set -euo pipefail
SRC=${1:?src dir}; BASE=${2:-1c67757}
CUDA=${CUDA:-/opt/llm/cuda-11.8}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -d "$SRC/.git" ] || git clone https://github.com/ggml-org/llama.cpp.git "$SRC"
cd "$SRC"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo "error: uncommitted changes in $SRC" >&2; exit 1; fi
if git rev-parse -q --verify refs/heads/kepler >/dev/null; then # a branch of that name may hold work of its own
  old=kepler-old-$(date +%Y%m%d-%H%M%S); git branch -q -m kepler "$old"; echo "the existing branch kepler is now $old"
fi
git checkout -q "$BASE" && git checkout -q -b kepler
git am -q "$HERE"/patches/*.patch
export PATH=$CUDA/bin:$PATH LD_LIBRARY_PATH=$CUDA/lib64
# - sm_35 SASS also runs on cc 3.7 (driver 470 reports K40c/GK180 and K80/GK210 as 3.7)
# - toolkit is not in the linker path -> rpath, else libcudart.so.11.0 is unresolved at link time
# - VM CPU model is IvyBridge: master's GGML_NATIVE=OFF defaults to AVX2/FMA -> SIGILL
cmake -B build-sm35 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=35 \
  -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DGGML_NATIVE=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_BMI2=OFF \
  -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,$CUDA/lib64" -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath,$CUDA/lib64"
cmake --build build-sm35 -j"$(nproc)" --target llama-bench test-backend-ops llama-server llama-cli llama-perplexity test-export-graph-ops
