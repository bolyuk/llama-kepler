# decode attention with cell lists from 4096 cells on and the new kernel, in the server with the draft head: old rules against new ones
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099; K=/opt/llm/tmp/l8k.kld; D=/opt/llm/tmp/kld
git checkout -q -- . && git apply /opt/llm/tmp/pf123.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server llama-bench llama-perplexity test-backend-ops 2>&1 | grep -E " error|rror:|Built target llama-bench$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_MTP_SKETCH=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU"
for v in "KG_QSA_DEC=0 KG_QSA_LISTS_DEC=2.9" "KG_QSA_DEC=16" "KG_QSA_DEC=16" "KG_QSA_DEC=0 KG_QSA_LISTS_DEC=2.9"; do $E $v build-rig/bin/llama-server $M -a q -c 65536 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab207.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== $v"; python3 $R/head_test.py $U h | tail -1; for n in 5000 24000 50000; do python3 $R/longtest.py $n $U; done; grep -aE "CUDA error|ASSERT|out of memory" /tmp/ab207.log | head -3
  kill $(pgrep -x llama-server); wait $pid 2>/dev/null; done
echo QDONE
