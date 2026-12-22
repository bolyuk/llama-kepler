#!/bin/bash
# A/B of the q8r scale table (KG_Q8R_DTAB) and the persistent 2-column kernel on cc 3.7 (KG_Q8R_T2_CC37)
# with twice the blocks per SMX (KG_Q8R_T2_OCC37), 0075: server MTP n-max 1, plain decode, pp2-4 (verify widths), prefill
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
OFF="KG_Q8R_DTAB=0 KG_Q8R_T2_CC37=0 KG_Q8R_T2_OCC37=1"
srv off $OFF; srv all A=1; srv occ-no-tab KG_Q8R_DTAB=0; srv occ-no-tab KG_Q8R_DTAB=0; srv all A=1; srv off $OFF
for v in "$OFF" A=1 A=1 "$OFF"; do echo "== bench $v"; $E $v build-rig/bin/llama-bench $M -p 2,3,4,512 -n 128 -r 3 2>/dev/null | grep -E "tg|pp" | awk -F'|' '{print $(NF-2), $(NF-1)}'; done
echo AB75DONE
