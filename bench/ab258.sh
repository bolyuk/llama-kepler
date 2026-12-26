# Greedy texts with up to two drafts differed between two runs of one binary (ab256): which part is not deterministic? 0139 + router for 3 tokens, head A1
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; Q=/opt/llm/models/qwen4; U=http://127.0.0.1:8099
git checkout -q -- .; rm -f ggml/src/ggml-cuda/kepler-kvtier.cu ggml/src/ggml-cuda/kepler-kvtier.cuh
git apply /opt/llm/tmp/i8r/upto-router3.diff || { echo QDONE; exit 1; }
cmake build-rig > /dev/null 2>&1; cmake --build build-rig -j4 --target llama-server > /tmp/ab258-build.txt 2>&1 || { grep -E "rror:" /tmp/ab258-build.txt; echo "BUILD FAILED"; echo QDONE; exit 1; }
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib
run() { t=$1; n=$2; shift 2
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 "$@" build-rig/bin/llama-server -m $Q/tmp-Mix-head.gguf -a q -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 8192 -np 1 \
    -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max $n > /tmp/ab258-$t.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 /opt/llm/tmp/i8r/sametext.py $U $t 10 300 || tail -5 /tmp/ab258-$t.log; kill $pid; wait $pid 2>/dev/null; }
run one 1
run always2 2 KG_MTP_ADAPT=0
run rule 2
run router2 2 KG_MTP_ADAPT=0 KG_SITE_ROUTER_N=2
run nosam 2 KG_MTP_ADAPT=0 KG_MTP_SAM=0
run nosite 2 KG_MTP_ADAPT=0 KG_HC_SITE=0
run nograph 2 KG_MTP_ADAPT=0 GGML_CUDA_DISABLE_GRAPHS=1
run nodefer 2 KG_MTP_ADAPT=0 KG_AR_DEFER=0
run always2b 2 KG_MTP_ADAPT=0
date +%T; echo QDONE
