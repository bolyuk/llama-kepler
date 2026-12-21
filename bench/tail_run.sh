#!/bin/bash
# decode graph cache on/off on short prompt tails: 0 1 0 1, compared on the last server
D=/opt/llm/tmp/reuse; cd /opt/llm/llama.cpp-master
i=0
for spec in "gc0 KG_GRAPH_CACHE=0" "gc1 KG_GRAPH_CACHE=1" "gc1nomtp KG_GRAPH_CACHE=1" "gc0nomtp KG_GRAPH_CACHE=0"; do
  set -- $spec; tag=$1
  S="--spec-type draft-mtp --spec-draft-n-max 1"; [[ $tag == *nomtp ]] && S=""
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 $2 \
    build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU \
    -ngl 99 -fa 1 -sm tensor -ts 50/50 -c 4096 -np 1 --host 127.0.0.1 --port 8099 $S > /tmp/tail-$tag.srv.log 2>&1 &
  pid=$!
  for i in $(seq 1 240); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== $tag"
  python3 $D/tail_test.py gen http://127.0.0.1:8099 /tmp/tail-$tag.json
  [ $tag = gc0nomtp ] && python3 $D/tail_test.py cmp http://127.0.0.1:8099 /tmp/tail-gc0nomtp.json /tmp/tail-gc1nomtp.json /tmp/tail-gc0.json /tmp/tail-gc1.json
  kill $pid; wait $pid 2>/dev/null
done
echo TAILDONE
