#!/bin/bash
# usage: ctxtry.sh <n_ctx> [extra args]; starts llama-server (tensor 50/50, MTP), one short request, prints memory, stops
c=$1; shift
cd /opt/llm/llama.cpp-master
env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 build-rig/bin/llama-server \
  -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 \
  -sm tensor -ts 50/50 -c $c -np 1 --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 "$@" > /tmp/ctx-$c.log 2>&1 &
pid=$!
for i in $(seq 1 150); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 2; done
if kill -0 $pid 2>/dev/null; then
  r=$(curl -s http://127.0.0.1:8099/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}],\"max_tokens\":16}" | python3 -c "import json,sys; d=json.load(sys.stdin); print(\"tg %.1f\" % d[\"timings\"][\"predicted_per_second\"])" 2>&1)
  echo "c=$c $* OK $r mem: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr "\n" " ")"
  kill $pid; wait $pid 2>/dev/null
else
  echo "c=$c $* FAIL: $(grep -iE "out of memory|alloc|error" /tmp/ctx-$c.log | head -2 | cut -c1-160)"
fi
