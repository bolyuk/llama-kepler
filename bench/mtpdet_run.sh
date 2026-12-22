#!/bin/bash
# determinism with MTP + SAM on: barrier (0071) off/on, alternating
D=/opt/llm/tmp/reuse; cd /opt/llm/llama.cpp-master
M=/opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
for v in 0 1 0 1; do
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_HC_BARRIER=$v \
    build-rig/bin/llama-server -m $M -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -c 4096 -np 1 \
    --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max 1 > /tmp/mtpdet.srv.log 2>&1 &
  pid=$!
  for i in $(seq 1 240); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== barrier=$v $(date +%T)"; PYTHONHASHSEED=0 python3 $D/mtpdet_test.py http://127.0.0.1:8099 /tmp/tail-gc0nomtp.json 50 64
  kill $pid; wait $pid 2>/dev/null
done
echo MTPDETDONE
