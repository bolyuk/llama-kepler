# Draft limits after 0139-0141 and a third draft token with the head A1 (never measured with these kernels): ten kinds of text, bench/draftlog.py. Expects the build of 0141 in build-rig
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; Q=/opt/llm/models/qwen4; U=http://127.0.0.1:8099
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib
run() { t=$1; n=$2; shift 2; echo "== $t $(date +%T)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 "$@" build-rig/bin/llama-server -m $Q/tmp-Mix-head.gguf -a q -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 102400 -np 1 \
    -ub 1024 --spec-draft-n-ubatch 256 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max $n > /tmp/ab264-$t.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 /opt/llm/tmp/i8r/draftlog.py $U /tmp/ab264-$t.log /opt/llm/tmp/rt-264-$t.txt | tee /tmp/ab264-$t.txt
  awk '{s += $2; n++} END {printf "mean of %d kinds: %.2f t/s\n", n, s/n}' /tmp/ab264-$t.txt
  echo "errors $(grep -acE 'CUDA error|ASSERT|out of memory' /tmp/ab264-$t.log), $(nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' ')"
  kill $pid; wait $pid 2>/dev/null; }
run n2-70-60 2
run n3-70-60 3
run n3-80-70 3 KG_MTP_ADAPT=0.80 KG_MTP_ADAPT_DOWN=0.70
run n2-60-50 2 KG_MTP_ADAPT=0.60 KG_MTP_ADAPT_DOWN=0.50
run n2-75-65 2 KG_MTP_ADAPT=0.75 KG_MTP_ADAPT_DOWN=0.65
run n2-70-60b 2
date +%T; echo QDONE
