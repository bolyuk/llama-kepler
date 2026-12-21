#!/bin/bash
# A/B: PLE resident in anonymous RAM (--lazy-mode off) vs on-demand mmap (auto), server MTP
D=/opt/llm/tmp/reuse; cd /opt/llm/llama.cpp-master
for m in off auto off; do
  t0=$SECONDS
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 \
    build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU \
    -ngl 99 -fa 1 -sm tensor -ts 50/50 -c 32768 -np 1 --host 127.0.0.1 --port 8099 --load-mode none --lazy-mode $m \
    --spec-type draft-mtp --spec-draft-n-max 1 > /tmp/ple2-$m.srv.log 2>&1 &
  pid=$!
  for i in $(seq 1 240); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== $m load $((SECONDS - t0)) s"
  python3 $D/ple_ram.py http://127.0.0.1:8099 $pid sda
  kill $pid; wait $pid 2>/dev/null
done
echo PLE2DONE
