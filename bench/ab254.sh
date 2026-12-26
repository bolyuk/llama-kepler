# 256k, step 2c: new cells written through VRAM, next layer copied ahead, scores in slices. A: -c 102400 against ab253; B: -c 261888 -ub 1024, tasks at 180k and 250k
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
git checkout -q -- .; rm -f ggml/src/ggml-cuda/kepler-kvtier.cu ggml/src/ggml-cuda/kepler-kvtier.cuh
git apply /opt/llm/tmp/i8r/kvtier3.diff || { echo QDONE; exit 1; }
cmake build-rig > /dev/null; cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E " error|rror:|Built target llama-server$"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_MTP_SKETCH=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -a q -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099"
up() { t=$1; shift; echo "== $t $(date +%T)"; "$@" > /tmp/ab254-$t.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done; grep -a "kv_tier" /tmp/ab254-$t.log | cut -c1-200; m; }
down() { m; grep -acE "CUDA error|ASSERT|out of memory" /tmp/ab254-$t.log; kill $pid; wait $pid 2>/dev/null; }
m() { nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' '; free -m | sed -n 2p; }
for a in 0 1; do
up ahead$a $E KG_KV_HOST=1 KG_KV_SLOT_MIB=310 KG_KV_AHEAD=$a build-rig/bin/llama-server $M -c 102400 -ub 1024 --spec-draft-n-ubatch 256
python3 $R/grouptest.py $U ahead$a || tail -8 /tmp/ab254-ahead$a.log
for d in 24000 96000; do timeout 1500 python3 $R/kvstep.py $U $d 1500; done; down; done
up big $E KG_KV_HOST=1 KG_KV_SLOT_MIB=${SLOT:-300} build-rig/bin/llama-server $M -c 261888 -ub 1024 --spec-draft-n-ubatch 256 --cache-ram 0 --ctx-checkpoints 4
for p in long180 long250; do echo "== $p $(date +%T)"; python3 /opt/llm/tmp/i8r/tasks.py $U /opt/llm/tmp/i8r/tasks-ub1024-$p.json $p; m
grep -a "prompt eval time" /tmp/ab254-big.log | sort -t/ -k2 -n | tail -1 | cut -c1-200
grep -a " eval time" /tmp/ab254-big.log | grep -v prompt | tail -12 | grep -oE "[0-9.]+ tokens per second" | tr '\n' ' '; echo; done; down
echo QDONE
