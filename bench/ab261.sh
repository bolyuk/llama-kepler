# Second try after ab259 (peers were still flushed at the end of a graph). The same kernels in every round (KG_AR_PRESEND): are greedy texts reproducible now, and what does it do to the speed? 0139 + arsend, head A1. n1 / n2 = most drafts
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; Q=/opt/llm/models/qwen4; U=http://127.0.0.1:8099
git checkout -q -- .; rm -f ggml/src/ggml-cuda/kepler-kvtier.cu ggml/src/ggml-cuda/kepler-kvtier.cuh
git apply /opt/llm/tmp/i8r/upto-arsend2.diff || { echo QDONE; exit 1; }
cmake build-rig > /dev/null 2>&1; cmake --build build-rig -j4 --target llama-server > /tmp/ab261-build.txt 2>&1 || { grep -E "rror:" /tmp/ab261-build.txt; echo "BUILD FAILED"; echo QDONE; exit 1; }
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib
run() { t=$1; n=$2; shift 2
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_GRAPH_MEM_LOG=1 "$@" build-rig/bin/llama-server -m $Q/tmp-Mix-head.gguf -a q -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 102400 -np 1 \
    -ub 1024 --spec-draft-n-ubatch 256 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max $n > /tmp/ab261-$t.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 /opt/llm/tmp/i8r/sametext.py $U $t 10 300 || tail -5 /tmp/ab261-$t.log
  [ -n "$SPEED" ] && python3 /opt/llm/tmp/i8r/draftlog.py $U /tmp/ab261-$t.log /opt/llm/tmp/rt-261-$t.txt
  echo "captures $(grep -a limit_instances /tmp/ab261-$t.log | grep -c 'device 0') $(grep -a limit_instances /tmp/ab261-$t.log | grep -c 'device 1'), errors $(grep -acE 'CUDA error|ASSERT|out of memory' /tmp/ab261-$t.log), $(nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' ')"
  kill $pid; wait $pid 2>/dev/null; }
run new-n1 1
SPEED=1
run new-n2 2
run old-n2 2 KG_AR_PRESEND=0
run new-n2b 2
date +%T; echo QDONE
