# lower limit for the grouped expert GEMM, distance to a reference with other batches, server prompts and chat turns
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; D=/opt/llm/tmp/kld; K=/opt/llm/tmp/l8k.kld; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0"
L="LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"; O="LD_LIBRARY_PATH=/opt/llm/tmp/lib120:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU"
for m in 100 48 24 12; do $E $L KG_ID_GEMV_MAX=$m build-rig/bin/llama-bench $M -p 16,32,48,64,80,96 -n 0 -r 5 -b 2048 -ub 1024 2>/dev/null | grep "pp" | awk -F'|' -v v=$m 'BEGIN{printf "limit %s:", v} {printf "%s %s;", $(NF-2), $(NF-1)} END{print ""}' | tr -s ' '; done
P="build-rig/bin/llama-perplexity $M -b 1024 -c 8192 --chunks 2 -f"
for t in wikitext-2-raw-test.txt code-py-cpp.txt; do
timeout 600 $E $O $P $D/$t -ub 256 --save-all-logits $K > /tmp/l8k0.log 2>&1; echo "== $t, reference exit $?"
timeout 600 $E $O $P $D/$t -ub 512 --kl-divergence-base $K --kl-divergence 2>&1 | grep -aE "Mean    KLD|Same top p:" | sed 's/^/old /'
timeout 600 $E $L KG_ID_GEMV_MAX=64 $P $D/$t -ub 512 --kl-divergence-base $K --kl-divergence 2>&1 | grep -aE "Mean    KLD|Same top p:" | sed 's/^/new /'
done; rm -f $K
for v in "$O" "$L KG_ID_GEMV_MAX=64"; do $E KG_MTP_SKETCH=1 $v build-rig/bin/llama-server $M -a q -c 32768 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab202.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== server, $v"; for i in 1 2; do python3 $R/ppsrv.py $U 16000; done; python3 $R/turns.py $U 6000 > /tmp/turns.txt; head -5 /tmp/turns.txt; python3 $R/longtest.py 24000 $U; grep -aE "CUDA error|ASSERT|out of memory" /tmp/ab202.log | head -3; kill $pid; wait $pid 2>/dev/null; done
echo QDONE
