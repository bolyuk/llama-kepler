# time per graph boundary in steady decode: the same answer 5 times, graphs cut into pieces of 512 / 24 / 12 / 6 nodes
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; U=http://127.0.0.1:8099
for ch in 512 24 12 6 512; do
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_GRAPH_MEM_LOG=1 KG_GRAPH_MAX_INST=0 GGML_CUDA_GRAPH_CHUNK_SIZE=$ch LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib \
  timeout -s KILL 240 build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -a q -c 32768 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab165-$ch.log 2>&1 &
  pid=$!; for i in $(seq 1 200); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  r=""; for k in 1 2 3 4 5; do r="$r $(curl -s -m 60 $U/completion -d '{"prompt":"Write a long story about a lighthouse keeper.","n_predict":600,"temperature":0}' | python3 -c 'import json,sys; t=json.load(sys.stdin)["timings"]; n=t["predicted_n"]; print("%.2f(%.3f ms/round)" % (t["predicted_per_second"], t["predicted_ms"]/(n-t["draft_n_accepted"])))')"; done
  echo "nodes per piece $ch: $r | instances $(grep -a 'limit_instances: device 0' /tmp/ab165-$ch.log | sed -E 's/.* ([0-9]+) instances.*/\1/' | sort -n | tail -1)"
  kill $pid; wait $pid 2>/dev/null
done
echo QDONE
