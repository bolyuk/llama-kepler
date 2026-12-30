#!/bin/bash
# ab274: q4_0 b64 experts (KG_Q40B64=1, converted file) against iq4_xs: decode at a fixed number of drafts, prompt speed
cd /opt/llm/llama.cpp-master; export LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib
D=/opt/llm/models/qwen4; A=$D/Qwen4-35B-A3B-abliterated-Mix-33G-headA1.gguf; B=$D/tmp-q40b64.gguf
E="CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0"
bench() { env $E KG_Q40B64=$2 build-rig/bin/llama-bench -m $1 -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ub 1024 -b 4096 -ctk q8_0 -ctv q4_0 -p 4096 -n 128 -r 3 2>/dev/null | grep -E "pp4096|tg128"; }
run() { tag=$1; m=$2; q=$3; nm=$4
  env $E KG_KV_HOST=1 KG_KV_SLOT_MIB=250 KG_Q40B64=$q build-rig/bin/llama-server -m $m -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -c 409600 --cache-ram 0 --ctx-checkpoints 4 \
    -ub 1024 --spec-draft-n-ubatch 256 -ctk q8_0 -ctv q4_0 -ctkd q8_0 -ctvd q8_0 -np 1 --spec-type draft-mtp --spec-draft-n-max $nm --port 8098 > /tmp/s274_$tag.log 2>&1 & P=$!
  for i in $(seq 1 150); do curl -sf http://127.0.0.1:8098/health | grep -q ok && break; sleep 1; done
  python3 /opt/llm/tmp/reuse/head_test.py http://127.0.0.1:8098 $tag; nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd' '
  [ $tag = b2 ] && curl -s http://127.0.0.1:8098/v1/chat/completions -d '{"messages":[{"role":"user","content":"Что такое хеш-таблица? Два предложения."}],"max_tokens":400,"temperature":0}' | cut -c1-900
  kill $P; wait $P 2>/dev/null; }
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd' '
bench $A 0; bench $B 1; bench $A 0; bench $B 1
run a2 $A 0 2; run b2 $B 1 2; run a1 $A 0 1; run b1 $B 1 1; echo DONE274
