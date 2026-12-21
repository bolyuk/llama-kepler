#!/bin/bash
# usage: reuse_run.sh <tag> [ENV=VAL ...]; starts build-rig llama-server on 127.0.0.1:8099, runs reuse_test.py, stops it
tag=$1; shift
cd /opt/llm/llama.cpp-master
env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_MTP_DEBUG=1 "$@" \
  build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU \
  -ngl 99 -fa 1 -sm tensor -ts 50/50 -c 4096 -np 1 --host 127.0.0.1 --port 8099 \
  --spec-type draft-mtp --spec-draft-n-max 1 > /tmp/reuse-$tag.srv.log 2>&1 &
pid=$!
for i in $(seq 1 150); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 2; done
echo "== $tag $*"
python3 "$(dirname "$0")/reuse_test.py" http://127.0.0.1:8099 /tmp/reuse-$tag.json
grep -ciE "stale deferred" /tmp/reuse-$tag.srv.log
grep -E "inconsistent|failed to process|GGML_ASSERT|deferred catch-up decode" /tmp/reuse-$tag.srv.log | sort | uniq -c | head
kill $pid; wait $pid 2>/dev/null
