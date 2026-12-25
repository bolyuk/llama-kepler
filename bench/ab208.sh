# top-k of the indexer: cheaper digit sums, a sample from 3072 columns on; against 0123 (lib123). Then the server with a 24k and a 50k prompt
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
bash /opt/llm/tmp/i8r/tkb.sh | grep -v QDONE
rm -rf /opt/llm/tmp/lib123; mkdir -p /opt/llm/tmp/lib123; cp -a build-rig/bin/*.so* /opt/llm/tmp/lib123/
git apply /opt/llm/tmp/pf124.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server llama-bench llama-perplexity test-backend-ops 2>&1 | grep -E " error|rror:|Built target llama-bench$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0"
L="LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"; O="LD_LIBRARY_PATH=/opt/llm/tmp/lib123:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU"
$E $L build-rig/bin/test-backend-ops test -o TOP_K 2>&1 | grep -aE "FAIL|tests passed" | sort | uniq -c | head
for v in "$O" "$L"; do $E KG_MTP_SKETCH=1 $v build-rig/bin/llama-server $M -a q -c 65536 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab208.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== $v"; python3 $R/head_test.py $U h | tail -1; for n in 5000 24000 50000; do python3 $R/longtest.py $n $U; done; grep -aE "CUDA error|ASSERT|out of memory" /tmp/ab208.log | head -3
  kill $(pgrep -x llama-server); wait $pid 2>/dev/null; done
echo QDONE
