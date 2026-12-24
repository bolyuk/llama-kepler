# suffix drafts of up to 5 or 7 tokens while the cursor stays locked on (A22)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099; I=/opt/llm/tmp/i8r
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git apply $I/sam7.diff || { echo QDONE; exit 1; }
cmake --build build-rig --target llama-server -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"; ok=${PIPESTATUS[0]}
git apply -R $I/sam7.diff
[ $ok -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
for s in 3 5 7 3; do
$B KG_SAM_MAX=$s build-rig/bin/llama-server $M -a q -c 32768 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve -lv 4 \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab192-$s.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
python3 $R/edittest.py $U m$s src/llama-context.cpp; python3 $R/head_test.py $U m$s | tail -1; grep -aE "RS buffer|recurrent|replay" /tmp/ab192-$s.log | head -4 | cut -c1-200
nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd/
grep -aE "CUDA error|ASSERT|out of memory" /tmp/ab192-$s.log | head -3; kill $pid; wait $pid 2>/dev/null
done
echo QDONE
