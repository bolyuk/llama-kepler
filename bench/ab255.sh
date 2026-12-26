# How many captured graphs do two draft lengths need? KG_GRAPH_MAX_INST 120 / 160 / 200 / 400: captures, free VRAM, speed (head A1, rule of 0137, -c 102400 as in production)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; Q=/opt/llm/models/qwen4; U=http://127.0.0.1:8099
git checkout -q -- .; rm -f ggml/src/ggml-cuda/kepler-kvtier.cu ggml/src/ggml-cuda/kepler-kvtier.cuh; cmake build-rig > /dev/null 2>&1
git apply /opt/llm/tmp/i8r/idxslice.diff && git apply /opt/llm/tmp/i8r/roundtime.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E " error|rror:|Built target llama-server$"
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib
for n in 120 160 200 400; do echo "== $n $(date +%T)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_GRAPH_MEM_LOG=1 KG_GRAPH_MAX_INST=$n build-rig/bin/llama-server -m $Q/tmp-Mix-head.gguf -a q -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 102400 -np 1 \
    -ub 1024 --spec-draft-n-ubatch 256 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max 2 > /tmp/ab255-$n.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 /opt/llm/tmp/i8r/draftlog.py $U /tmp/ab255-$n.log /opt/llm/tmp/rt-i$n.txt; python3 /opt/llm/tmp/i8r/roundtime.py /opt/llm/tmp/rt-i$n.txt | grep -E "^n[12]"
  grep -a "limit_instances" /tmp/ab255-$n.log | grep "device 0" | awk '{for(i=1;i<=NF;i++){if($i=="free"&&(m==""||$(i+1)<m))m=$(i+1); if($i=="dropped")d+=$(i+1); if($i=="instances"&&$(i-1)>x)x=$(i-1)} n++} END {print "captures", n, "dropped graphs", d, "most instances", x, "least free MiB", m}'
  nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' '; echo; kill $pid; wait $pid 2>/dev/null; done
git checkout -q -- .; cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E "rror:|Built target llama-server$"; date +%T; echo QDONE
