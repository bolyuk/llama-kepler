#!/bin/bash
# usage: srvtest.sh <tag> [extra server args...]; starts llama-server on 127.0.0.1:8099, runs 3 rounds x 3 prompts, kills it
tag=$1; shift
cd /opt/llm/llama.cpp-master
env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 $SRVENV build-rig/bin/llama-server \
  -m ${MODEL:-/opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf} -ot per_layer_token_embd=CPU -ngl 99 -fa 1 \
  -sm ${SM:-tensor} -ts ${TS:-50/50} -c 4096 -np 1 --host 127.0.0.1 --port 8099 "$@" > /tmp/srv-$tag.log 2>&1 &
pid=$!
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; sleep 2; done
P1='Write a detailed explanation of how a hash table works, including collision resolution strategies and their trade-offs.'
P2='Напиши подробное объяснение того, как работает хеш-таблица, включая стратегии разрешения коллизий и их компромиссы.'
P3='Write a Python function that parses an ISO 8601 date string without using datetime, with tests.'
for r in 1 2 3; do for n in 1 2 3; do
  eval p=\$P$n
  body=$(python3 -c 'import json,sys;print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":256,"temperature":0}))' "$p")
  curl -s http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d "$body" | python3 -c '
import json,sys; d=json.load(sys.stdin); t=d.get("timings",{})
print("r'$r' p'$n'", "pred", t.get("predicted_n"), "tg %.2f"%t.get("predicted_per_second",0), "pp %.1f"%t.get("prompt_per_second",0), "draft", t.get("draft_n"), "acc", t.get("draft_n_accepted"))'
done; done
kill $pid; wait $pid 2>/dev/null
