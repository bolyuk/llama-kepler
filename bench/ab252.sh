# What does a change between one and two drafts cost? round times by the rounds before (bench/roundtime.diff, roundtime.py), head A1, rule of 0137
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; U=http://127.0.0.1:8099
git checkout -q -- .; rm -f ggml/src/ggml-cuda/kepler-kvtier.cu ggml/src/ggml-cuda/kepler-kvtier.cuh; cmake build-rig > /dev/null # ab251 leaves bench/kvtier.diff in the tree
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git apply /opt/llm/tmp/i8r/roundtime.diff && cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E " error|rror:|Built target llama-server$"
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib
srv() { t=$1; n=$2; shift 2; echo "== $t"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 "$@" build-rig/bin/llama-server -m $Q/tmp-Mix-head.gguf -a q -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 8192 -np 1 \
    -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max $n > /tmp/ab252-$t.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 /opt/llm/tmp/i8r/draftlog.py $U /tmp/ab252-$t.log /opt/llm/tmp/rt-$t.txt; python3 /opt/llm/tmp/i8r/roundtime.py /opt/llm/tmp/rt-$t.txt; kill $pid; wait $pid 2>/dev/null; }
srv rule 2
srv one 1
srv rule-inst 2 KG_GRAPH_MAX_INST=400
git checkout -q -- .; cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E "rror:|Built target llama-server$"; date +%T; echo QDONE
