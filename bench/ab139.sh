# decode at long context: keys of the indexer read once per round (KG_QSA_INDEX_DEC), top-k through a sampled bound (KG_TOPK_SAMPLE)
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099; C=/opt/llm/cuda-11.8
git diff --quiet || { echo "tree not clean"; echo QDONE; exit 1; }
git apply $R/idxdec.diff || { echo QDONE; exit 1; }
cmake --build build-rig --target llama-server llama-bench llama-perplexity test-backend-ops -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
python3 $R/spillgate.py build-rig/bin/libggml-cuda.so /tmp/spill-baseline.txt | tail -3
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
for o in TOP_K LIGHTNING_INDEXER; do echo "== $o"; $E build-rig/bin/test-backend-ops -o $o 2>&1 | grep -aE "FAIL|tests passed" | tail -4; done
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
for v in 0 1; do
$E KG_QSA_INDEX_DEC=$v KG_TOPK_SAMPLE=$v build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab139-$v.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
echo "== new=$v"; python3 $R/head_test.py $U v$v | tail -7
timeout 900 python3 $R/longtest.py 98000 $U; nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/
grep -aE "CUDA error|out of memory|ASSERT" /tmp/ab139-$v.log | head -3; kill $pid; wait $pid 2>/dev/null
done
echo QDONE
