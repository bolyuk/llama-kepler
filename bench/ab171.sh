# site kernel for 3 and 4 tokens (0112): always two drafts with / without it, then the threshold of the second draft. No graph limit, so only the pass counts
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; U=http://127.0.0.1:8099; R=/opt/llm/tmp/reuse
git reset -q --hard 354f0fb && git apply $R/0112.diff || { echo "patch failed"; echo QDONE; exit 1; }
cmake --build build-rig --target llama-server llama-bench llama-perplexity llama-cli -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
run() { l=$1; nm=$2; shift 2
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_GRAPH_MAX_INST=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib "$@" \
  timeout -s KILL 400 build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -a q -c 32768 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max $nm --host 127.0.0.1 --port 8099 > /tmp/ab171-$l.log 2>&1 &
  pid=$!; for i in $(seq 1 200); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  timeout 150 python3 $R/head_test.py $U $l > /tmp/ab171-$l.txt; grep -E "TOTAL" /tmp/ab171-$l.txt; awk '{printf "%s ", $3}' /tmp/ab171-$l.txt; echo; grep -aE "CUDA error|ASSERT" /tmp/ab171-$l.log | head -3
  kill $pid; wait $pid 2>/dev/null; }
run always2-old 2 KG_MTP_ADAPT=0 KG_HC_SITE=2
run always2-new 2 KG_MTP_ADAPT=0
run n1          1 KG_X=0
run a85         2 KG_X=0
run a75         2 KG_MTP_ADAPT=0.75
run a65         2 KG_MTP_ADAPT=0.65
run a55         2 KG_MTP_ADAPT=0.55
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/
echo QDONE
