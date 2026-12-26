# 256k, step 2b: K/V of the target in host RAM behind a table in VRAM (KG_KV_HOST=1) at -c 102400: same texts? cost per round?
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
if [ -z "$(git status --short -uno)" ]; then git apply /opt/llm/tmp/i8r/kvtier.diff || { echo QDONE; exit 1; }; fi
cmake build-rig > /dev/null; cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E " error|rror:|Built target llama-server$"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_MTP_SKETCH=1 KG_QSA_LISTS_DEC=${LD:-0} LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
run() { t=$1; shift; echo "== $t $(date +%T)"
$E "$@" build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab247-$t.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
grep -a "kv_tier\|KV buffer" /tmp/ab247-$t.log | cut -c1-200
python3 $R/grouptest.py $U $t || tail -8 /tmp/ab247-$t.log
for d in 24000 96000; do timeout 1500 python3 $R/kvstep.py $U $d 1500; done
nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' '; echo; grep -acE "CUDA error|ASSERT" /tmp/ab247-$t.log; kill $pid; wait $pid 2>/dev/null; }
run ref KG_KV_HOST=0
run host KG_KV_HOST=1
run host22k KG_KV_HOST=1 KG_KV_SLOT_MIB=122
git checkout -q -- .; rm -f ggml/src/ggml-cuda/kepler-kvtier.cu ggml/src/ggml-cuda/kepler-kvtier.cuh; cmake build-rig > /dev/null; cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E "rror:|Built target llama-server$"; echo QDONE
