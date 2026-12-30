#!/bin/bash
# server of <bin dir> with the production flags on port 8098, then kvrace.py. usage: kvrace.sh <tag> <bin dir> [ENV=...]
tag=$1; B=$2; shift 2
M=/opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G-headA1.gguf
env LD_LIBRARY_PATH=$B:/opt/llm/cuda-11.8/targets/x86_64-linux/lib CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_KV_HOST=1 KG_KV_SLOT_MIB=250 "$@" $B/llama-server -m $M \
  -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -c 409600 --cache-ram 0 --ctx-checkpoints 4 -ub 1024 --spec-draft-n-ubatch 256 -ctk q8_0 -ctv q4_0 \
  -ctkd q8_0 -ctvd q8_0 -np 1 --spec-type draft-mtp --spec-draft-n-max 2 --port 8098 > /tmp/kvrace_$tag.log 2>&1 & P=$!
for i in $(seq 1 200); do curl -sf http://127.0.0.1:8098/health | grep -q ok && break; timeout 1 tail -f /dev/null; done
echo "== $tag"; python3 /opt/llm/tmp/c2/kvrace.py http://127.0.0.1:8098 /opt/llm/tmp/c2/kvrace.txt ${N:-4} 500
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/; kill $P; wait $P 2>/dev/null
