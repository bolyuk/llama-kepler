# larger steps of n_kv for decode graphs (0113): long answers, KG_KV_STEP 0 (old) / 1024 / 2048 / 512, one draft; then two drafts
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; U=http://127.0.0.1:8099; R=/opt/llm/tmp/reuse
git reset -q --hard 354f0fb; git -c user.name=Claude -c user.email=claude@bolyuk.org am -q $R/0112.patch && git apply $R/0113.diff || { echo "patch failed"; echo QDONE; exit 1; }
cmake --build build-rig --target llama-server llama-bench llama-perplexity llama-cli -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
run() { l=$1; nm=$2; shift 2
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib "$@" \
  timeout -s KILL 600 build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -a q -c 32768 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max $nm --host 127.0.0.1 --port 8099 > /tmp/ab175-$l.log 2>&1 &
  pid=$!; for i in $(seq 1 200); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  timeout 150 python3 $R/head_test.py $U $l-short > /tmp/ab175-$l.txt; timeout 300 python3 $R/long_test.py $U $l-long 1200 >> /tmp/ab175-$l.txt; grep -E "TOTAL" /tmp/ab175-$l.txt; awk '!/TOTAL/{printf "%s ", $3}' /tmp/ab175-$l.txt; echo; grep -aE "CUDA error|ASSERT" /tmp/ab175-$l.log | head -3
  nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | paste -sd/; kill $pid; wait $pid 2>/dev/null; }
run s1024 1 KG_X=0
run s1024 1 KG_X=0
run s2048 1 KG_KV_STEP=2048
run s512  1 KG_KV_STEP=512
run n2    2 KG_X=0
echo QDONE
