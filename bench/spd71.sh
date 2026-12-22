#!/bin/bash
# speed A/B of the cross-block barrier (0071): server MTP and llama-bench small batches, alternating
D=/opt/llm/tmp/reuse; cd /opt/llm/llama.cpp-master
M=/opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
while pgrep -x llama-server >/dev/null; do sleep 3; done
for v in 0 1 1 0; do
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_HC_BARRIER=$v \
    build-rig/bin/llama-server -m $M -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -c 4096 -np 1 \
    --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max 1 > /tmp/spd71.srv.log 2>&1 &
  pid=$!
  for i in $(seq 1 240); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== srv-mtp barrier=$v"; python3 $D/ple_ram.py http://127.0.0.1:8099 $pid sda | grep "^r"
  kill $pid; wait $pid 2>/dev/null
done
for v in 0 1 1 0; do
  echo "== bench barrier=$v"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_HC_BARRIER=$v \
    build-rig/bin/llama-bench -m $M -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -p 2,3,4 -n 128 -r 5 2>/dev/null | grep -E "tg128|pp[234] "
done
echo SPDDONE
