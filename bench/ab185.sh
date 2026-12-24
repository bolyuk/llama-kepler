# A8: site + router in one kernel (build of a8b.diff) against the build of 0114, alternating
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; U=http://127.0.0.1:8099; R=/opt/llm/tmp/reuse
git status --short | head; cmake --build build-rig --target llama-server llama-perplexity llama-bench llama-cli -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
python3 $R/spillgate.py build-rig/bin/libggml-cuda.so | cut -c1-170 | tail -4
mkdir -p /opt/llm/tmp/libA8b; cp -a build-rig/bin/*.so* /opt/llm/tmp/libA8b/
run() { l=$1; L=$2; shift 2
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=/opt/llm/tmp/$L:$C/targets/x86_64-linux/lib "$@" \
  timeout -s KILL 600 build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -a q -c 32768 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab185-$l.log 2>&1 &
  pid=$!; for i in $(seq 1 200); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  timeout 150 python3 $R/head_test.py $U $l-short > /tmp/ab185-$l.txt; timeout 300 python3 $R/long_test.py $U $l-long 600 >> /tmp/ab185-$l.txt; grep -E "TOTAL" /tmp/ab185-$l.txt; awk '!/TOTAL/{printf "%s ", $3}' /tmp/ab185-$l.txt; echo; grep -aE "CUDA error|ASSERT|KG_AR" /tmp/ab185-$l.log | head -30
  nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | paste -sd/; kill $pid; wait $pid 2>/dev/null; }
run a8-1 libA8b KG_X=0
run base1 lib114 KG_X=0
run a8-2 libA8b KG_X=0
run base2 lib114 KG_X=0
echo QDONE
