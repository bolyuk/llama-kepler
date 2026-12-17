#!/bin/bash
# usage: mtprun.sh <tag> [extra env...]; writes /tmp/mtp-<tag>.txt
tag=$1; shift
cd /opt/llm/llama.cpp-master
env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 "$@" timeout 600 build-rig/bin/llama-speculative-simple \
  -m ${MODEL:-/opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf} -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -ts ${TS:-48/52} -sm ${SM:-layer} -c 1024 \
  --spec-type draft-mtp --spec-draft-n-max ${NMAX:-1} $XARGS -n 256 --temp 0 \
  -p "${PROMPT:-Write a detailed explanation of how a hash table works, including collision resolution strategies and their trade-offs.}" \
  > /tmp/mtp-$tag.out 2> /tmp/mtp-$tag.txt
grep -E "decoded|accept  |^DT" /tmp/mtp-$tag.txt
