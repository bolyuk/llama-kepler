# 0138: number of visible pools instead of the pool mask, scores of prompt batches in slices of 256 tokens: no table of the pool cells: same texts? prompt and decode speed, VRAM at -c 102400
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git apply /opt/llm/tmp/i8r/idxslice.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E " error|rror:|Built target llama-server$"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_MTP_SKETCH=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
run() { t=$1; shift; echo "== $t $(date +%T)"
$E "$@" build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab253-$t.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
grep -a "compute buffer" /tmp/ab253-$t.log | cut -c1-200; nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' '
python3 $R/grouptest.py $U $t || tail -8 /tmp/ab253-$t.log
for d in 24000 96000; do timeout 1500 python3 $R/kvstep.py $U $d 1500; done
nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' '; echo; grep -acE "CUDA error|ASSERT" /tmp/ab253-$t.log; kill $pid; wait $pid 2>/dev/null; }
run old    KG_QSA_COUNTS=0 KG_QSA_SLICE=0
run counts KG_QSA_TABLE=1 KG_QSA_SLICE=0
run slices KG_QSA_TABLE=1
run all
run old2   KG_QSA_COUNTS=0 KG_QSA_SLICE=0
echo QDONE
