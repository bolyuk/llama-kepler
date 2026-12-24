# device memory of the captured graphs in the model: cost per graph and per kernel, from the same decode cut into more pieces
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; U=http://127.0.0.1:8099
for ch in 512 12 4; do
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_GRAPH_MEM_LOG=1 KG_GRAPH_MAX_INST=0 GGML_CUDA_GRAPH_CHUNK_SIZE=$ch LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib \
  timeout -s KILL 240 build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -a q -c 32768 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab164-$ch.log 2>&1 &
  pid=$!; for i in $(seq 1 200); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  a=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd/)
  curl -s -m 60 $U/completion -d '{"prompt":"Write a long story about a lighthouse keeper.","n_predict":200,"temperature":0}' | grep -oE '"predicted_per_second":[0-9.]+' | tail -1
  b=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd/)
  echo "chunk $ch: MiB before $a after $b; last capture lines:"; for d in 0 1; do grep -a "limit_instances: device $d" /tmp/ab164-$ch.log | sort -t, -k4 | awk -v d=$d '{for(i=1;i<=NF;i++){if($i=="free")f=$(i+1); if($i=="instances"||$i=="instances,")n=$(i-1)} if(NR==1||f>F)F=f; if(NR==1||f<L)L=f; if(n>N)N=n} END{print "  dev",d,"free max/min",F,L,"instances max",N,"captures",NR}'; done
  kill $pid; wait $pid 2>/dev/null
done
echo QDONE
