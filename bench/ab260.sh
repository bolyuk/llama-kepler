# Repeat of ab256, whose build had failed: router inside the site kernel for 3 tokens (KG_SITE_ROUTER_N=3) against 2 tokens only: round time and texts, head A1 with up to two drafts, alternating
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; Q=/opt/llm/models/qwen4; U=http://127.0.0.1:8099
git checkout -q -- .; rm -f ggml/src/ggml-cuda/kepler-kvtier.cu ggml/src/ggml-cuda/kepler-kvtier.cuh
for d in upto-router4 roundtime; do git apply /opt/llm/tmp/i8r/$d.diff || { echo QDONE; exit 1; }; done
cmake build-rig > /dev/null 2>&1; cmake --build build-rig -j4 --target llama-server > /tmp/ab260-build.txt 2>&1 || { grep -E "rror:" /tmp/ab260-build.txt; echo "BUILD FAILED"; echo QDONE; exit 1; }
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib
for t in 2a 3a 2b 3b; do n=${t%?}; echo "== $t $(date +%T)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_SITE_ROUTER_N=$n build-rig/bin/llama-server -m $Q/tmp-Mix-head.gguf -a q -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 102400 -ub 1024 --spec-draft-n-ubatch 256 -np 1 \
    -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max 2 > /tmp/ab260-$t.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 /opt/llm/tmp/reuse/grouptest.py $U $t || tail -5 /tmp/ab260-$t.log
  python3 /opt/llm/tmp/i8r/draftlog.py $U /tmp/ab260-$t.log /opt/llm/tmp/rt-260-$t.txt; python3 /opt/llm/tmp/i8r/roundtime.py /opt/llm/tmp/rt-260-$t.txt | grep -E "^n[12]"
  grep -acE "CUDA error|ASSERT" /tmp/ab260-$t.log; kill $pid; wait $pid 2>/dev/null; done
git checkout -q -- .; date +%T; echo QDONE
