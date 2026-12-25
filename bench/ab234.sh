# 0132: exact lm_head for requests that need the whole row; against KG_TARGET_SKETCH=0
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git log --oneline | head -1
cmake --build build-rig --target llama-server llama-bench -j 4 2>&1 | grep -E " error|rror:|Built target llama-(server|bench)$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
for e in KG_TARGET_SKETCH=1 KG_TARGET_SKETCH=0; do echo "== $e"
$B $e build-rig/bin/llama-server $M -a q -c 40960 -ub 1024 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab234.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
python3 $R/exact.py $U; python3 $R/head_test.py $U head | tail -7; nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd/; grep -aE "CUDA error|out of memory|ASSERT" /tmp/ab234.log | head -3; kill $pid; wait $pid 2>/dev/null; done
echo QDONE
