#!/bin/bash
# greedy completion with Kepler GEMV on/off; prints both texts and the common-prefix length in chars
M=$1; N=${2:-200}; BIN=/opt/llm/llama.cpp-master/build-sm35/bin
P='The history of the Tesla K40 GPU begins in 2013, when NVIDIA'
for e in 0 1; do
  GGML_CUDA_KEPLER_GEMV=$e $BIN/llama-server -m $M -ngl 99 -fa on -c 2048 --port 8099 --host 127.0.0.1 >/tmp/ks-$e.log 2>&1 &
  pid=$!
  for i in $(seq 120); do curl -s 127.0.0.1:8099/health | grep -q ok && break; sleep 1; done
  curl -s 127.0.0.1:8099/completion -d "{\"prompt\":\"$P\",\"n_predict\":$N,\"temperature\":0,\"top_k\":1,\"cache_prompt\":false}" | python3 -c "import json,sys; print(json.load(sys.stdin)['content'])" > /tmp/greedy-$e.txt
  kill $pid; wait $pid 2>/dev/null
done
python3 - <<PY
a=open('/tmp/greedy-0.txt').read(); b=open('/tmp/greedy-1.txt').read()
n=0
while n<min(len(a),len(b)) and a[n]==b[n]: n+=1
print(f"common prefix {n} of {len(a)}/{len(b)} chars"); print("--- off:", a[:300].replace("\n"," ")); print("--- on: ", b[:300].replace("\n"," "))
PY
