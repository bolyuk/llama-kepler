#!/bin/bash
# ab273: KG_XGLU (blocks per expert of the MoE GLU), alternating runs; build first
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH
cmake --build build-rig -j 6 --target llama-server > /tmp/b273.log 2>&1 || { grep -i error /tmp/b273.log | head; exit 1; }
export LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib
M=/opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G-headA1.gguf
run() { tag=$1; shift
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_KV_HOST=1 KG_KV_SLOT_MIB=250 "$@" build-rig/bin/llama-server -m $M \
    -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -c 409600 --cache-ram 0 --ctx-checkpoints 4 -ub 1024 --spec-draft-n-ubatch 256 -ctk q8_0 -ctv q4_0 \
    -ctkd q8_0 -ctvd q8_0 -np 1 --spec-type draft-mtp --spec-draft-n-max 2 --port 8098 > /tmp/s273_$tag.log 2>&1 & P=$!
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8098/health | grep -q ok && break; sleep 1; done
  python3 /opt/llm/tmp/reuse/head_test.py http://127.0.0.1:8098 $tag; python3 /opt/llm/tmp/reuse/head_test.py http://127.0.0.1:8098 ${tag}2 | grep TOTAL
  nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd' '; kill $P; wait $P 2>/dev/null; }
run a0 KG_XGLU=0; run b3 KG_XGLU=3; run c1 KG_XGLU=1; run a0b KG_XGLU=0; run b3b KG_XGLU=3; echo DONE273
