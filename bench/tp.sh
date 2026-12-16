#!/bin/bash
# usage: tp.sh [env...]; tg32 with -sm tensor 50/50
cd /opt/llm/llama.cpp-master
env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 "$@" timeout 900 build-rig/bin/llama-bench \
  -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 \
  -ts ${TS:-50/50} -sm ${SM:-tensor} -p ${P:-0} -n ${N:-32} -r ${R:-1} 2>&1 | grep -E "tg|pp|error|failed" | grep -v "^|.*model"
