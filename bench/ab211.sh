# grouped expert GEMM: 3 columns per thread for 17-24 and 33-48 columns; indexer in decode with 16 keys per warp. Against 0124 (lib124)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; D=/opt/llm/tmp/kld; K=/opt/llm/tmp/l8k.kld; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
rm -rf /opt/llm/tmp/lib124; mkdir -p /opt/llm/tmp/lib124; cp -a build-rig/bin/*.so* /opt/llm/tmp/lib124/
git apply /opt/llm/tmp/pf125.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server llama-bench llama-perplexity test-backend-ops 2>&1 | grep -E " error|rror:|Built target llama-bench$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0"
L="LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"; O="LD_LIBRARY_PATH=/opt/llm/tmp/lib124:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
$E $L KG_ID_GEMV_MAX=8 build-rig/bin/test-backend-ops test -o MUL_MAT_ID 2>&1 | grep -aE "FAIL|tests passed" | sort | uniq -c | head
for v in old new new old; do [ $v = old ] && X="$O" || X="$L"; $E $X build-rig/bin/llama-bench $M -p 512,4096,8192 -n 0 -r 2 -b 2048 -ub 1024 2>/dev/null | grep "pp" | awk -F'|' -v v=$v '{print v, $(NF-2), $(NF-1)}'; done
P="build-rig/bin/llama-perplexity $M -b 1024 -c 8192 --chunks 2 -f"
timeout 600 $E $O $P $D/ru-wikipedia.txt -ub 512 --save-all-logits $K > /tmp/l8k0.log 2>&1; echo "== reference 0124, exit $?"
timeout 600 $E $L $P $D/ru-wikipedia.txt -ub 512 --kl-divergence-base $K --kl-divergence 2>&1 | grep -aE "Mean    KLD|Same top p:" | sed 's/^/new /'
rm -f $K
for v in "$O" "$L"; do $E KG_MTP_SKETCH=1 $v build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab211.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== $v"; python3 $R/head_test.py $U h | tail -1; for n in 24000 50000; do python3 $R/longtest.py $n $U; done; grep -aE "CUDA error|ASSERT|out of memory" /tmp/ab211.log | head -3
  kill $(pgrep -x llama-server); wait $pid 2>/dev/null; done
echo QDONE
