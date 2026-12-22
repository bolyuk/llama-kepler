#!/bin/bash
# A/B of the q8r scale table (KG_Q8R_DTAB, 0075): server MTP n-max 1, plain decode, pp2-4 (verify widths), prefill
R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1"
M="-m $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1"
srv() { # tag env...
  t=$1; shift
  $E "$@" build-rig/bin/llama-server $M -c 4096 -np 1 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max 1 > /tmp/ab75.srv.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 $R/head_test.py http://127.0.0.1:8099 $t || tail -5 /tmp/ab75.srv.log
  nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd' '
  kill $pid; wait $pid 2>/dev/null
}
srv dt0 KG_Q8R_DTAB=0; srv dt1 KG_Q8R_DTAB=1; srv dt1 KG_Q8R_DTAB=1; srv dt0 KG_Q8R_DTAB=0
for v in 0 1 1 0; do echo "== bench DTAB=$v"; $E KG_Q8R_DTAB=$v build-rig/bin/llama-bench $M -p 2,3,4,512 -n 128 -r 3 2>/dev/null | grep -E "tg|pp" | awk -F'|' '{print $(NF-2), $(NF-1)}'; done
echo AB75DONE
