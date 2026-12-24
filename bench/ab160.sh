# does the limit of captured graphs (0076) cause the cost of a change of the draft length? n-max 2 with the stock head, limit 120 / 0
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID; C=/opt/llm/cuda-11.8; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
git status --short; cmake --build build-rig --target llama-server llama-bench llama-perplexity -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
srv() { l=$1; nm=$2; shift 2
  env GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_GRAPH_MEM_LOG=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib "$@" \
  build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -a q -c 32768 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max $nm --host 127.0.0.1 --port 8099 > /tmp/ab160-$l.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== $l"; python3 $R/head_test.py $U head | tail -7
  a=$(grep -c "limit_instances: device 0" /tmp/ab160-$l.log); python3 $R/head_test.py $U head | tail -1
  b=$(grep -c "limit_instances: device 0" /tmp/ab160-$l.log); echo "captures on device 0: first pass $a, second pass $((b-a)); dropped in total: $(grep -a 'limit_instances: device 0' /tmp/ab160-$l.log | sed -E 's/.*dropped ([0-9]+).*/\1/' | awk '{s+=$1}END{print s}')"
  grep -a "limit_instances: device 0" /tmp/ab160-$l.log | tail -1 | cut -c1-200
  nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd/
  kill $pid; wait $pid 2>/dev/null; }
srv n1-120 1 KG_X=0
srv n2-120 2 KG_X=0
srv n2-inf 2 KG_GRAPH_MAX_INST=0
srv n2a-120 2 KG_MTP_ADAPT=0
srv n2a-inf 2 KG_MTP_ADAPT=0 KG_GRAPH_MAX_INST=0
echo QDONE
