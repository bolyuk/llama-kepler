#!/bin/bash
D=/opt/llm/tmp/reuse; cd /opt/llm/llama.cpp-master
for v in KG_HC_BARRIER=0 KG_HC_BARRIER=1 KG_HC_BARRIER=0 KG_HC_BARRIER=1 KG_HC_BARRIER=0 KG_HC_BARRIER=1; do
  sm=tensor; [ $v = SM=layer ] && sm=layer
  env PYTHONHASHSEED=0 CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 $v \
    build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU \
    -ngl 99 -fa 1 -sm $sm -ts 50/50 -c 4096 -np 1 --host 127.0.0.1 --port 8099 > /tmp/det4.srv.log 2>&1 &
  pid=$!
  for i in $(seq 1 240); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== $v $(date +%T)"; PYTHONHASHSEED=0 python3 $D/det3_test.py http://127.0.0.1:8099 /tmp/tail-gc0nomtp.json 100
  kill $pid; wait $pid 2>/dev/null
done
echo DET4DONE
