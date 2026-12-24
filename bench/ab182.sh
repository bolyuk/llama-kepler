# A7: the kernel that computes a partial result sends it to the host itself (KG_AR_EARLY 0/1)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; U=http://127.0.0.1:8099; R=/opt/llm/tmp/reuse
run() { l=$1; shift
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib "$@" \
  timeout -s KILL 600 build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -a q -c 32768 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab182-$l.log 2>&1 &
  pid=$!; for i in $(seq 1 200); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  timeout 150 python3 $R/head_test.py $U $l-short > /tmp/ab182-$l.txt; timeout 300 python3 $R/long_test.py $U $l-long 600 >> /tmp/ab182-$l.txt; grep -E "TOTAL" /tmp/ab182-$l.txt; awk '!/TOTAL/{printf "%s ", $3}' /tmp/ab182-$l.txt; echo; grep -aE "CUDA error|ASSERT|KG_AR" /tmp/ab182-$l.log | head -30
  nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | paste -sd/; kill $pid; wait $pid 2>/dev/null; }
run on1 KG_AR_EARLY=1
run off1 KG_AR_EARLY=0
run on2 KG_AR_EARLY=1
run off2 KG_AR_EARLY=0
echo QDONE
