# selective capture (0112a): a graph is only captured when there is room or a graph unused for 1 s; widths per context
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; U=http://127.0.0.1:8099; R=/opt/llm/tmp/reuse
git reset -q --hard 90dc449; git -c user.name=Claude -c user.email=claude@bolyuk.org am -q $R/0110.patch $R/0111.patch && git apply $R/0112x.diff || { echo "patch failed"; echo QDONE; exit 1; }
cmake --build build-rig --target llama-server llama-bench llama-perplexity llama-cli -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
run() { l=$1; nm=$2; shift 2
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_GRAPH_MEM_LOG=1 KG_WIDTH_LOG=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib "$@" \
  timeout -s KILL 400 build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -a q -c 32768 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max $nm --host 127.0.0.1 --port 8099 > /tmp/ab170-$l.log 2>&1 &
  pid=$!; for i in $(seq 1 200); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  for k in 1 2; do echo "$(timeout 120 python3 $R/head_test.py $U $l | tail -1)"; done
  nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | paste -sd/; grep -a "graph_log: device 0" /tmp/ab170-$l.log | tail -1 | cut -c1-170; grep -a kg_width /tmp/ab170-$l.log | tail -8 | sed 's/.*kg_width/  /'; grep -aE "CUDA error|ASSERT" /tmp/ab170-$l.log | head -3
  kill $pid; wait $pid 2>/dev/null; }
run n1-120-old 1 KG_GRAPH_STALE_MS=0
run n1-120     1 KG_X=0
run n2-120     2 KG_X=0
run n2-200     2 KG_GRAPH_MAX_INST=200
run n2-inf     2 KG_GRAPH_MAX_INST=0
run n1-200     1 KG_GRAPH_MAX_INST=200
echo QDONE
