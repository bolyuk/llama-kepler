#!/bin/bash
# stock vs chain-tuned MTP heads, n-max 1/2/3 with and without the p1 gate. Args: list of model:nmax:pnext
D=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
declare -A M=([base]=$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf [v3]=$Q/Mix-33G-mtp-v3.gguf [v5]=$Q/Mix-33G-mtp-v5.gguf)
for c in "$@"; do
  IFS=: read -r m n p <<< "$c"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_MTP_P_NEXT=$p \
    build-rig/bin/llama-server -m ${M[$m]} -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -c 4096 -np 1 \
    --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max $n > /tmp/head.srv.log 2>&1 &
  pid=$!
  for i in $(seq 1 400); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 $D/head_test.py http://127.0.0.1:8099 $c || tail -5 /tmp/head.srv.log
  kill $pid; wait $pid 2>/dev/null
done
echo HEADDONE
