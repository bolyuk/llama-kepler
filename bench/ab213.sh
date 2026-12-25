# expert GEMM: 3-column shapes + tiles grouped by shape; draft head without attention and experts on prompt tokens. Against 0124 (lib124)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099; D=/opt/llm/tmp/kld; K=/opt/llm/tmp/l8k.kld
git checkout -q -- . ; git apply /opt/llm/tmp/pf127.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server llama-bench llama-perplexity test-backend-ops 2>&1 | grep -E " error|rror:|Built target llama-bench$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0"
L="LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"; O="LD_LIBRARY_PATH=/opt/llm/tmp/lib124:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
$E $L KG_ID_GEMV_MAX=8 build-rig/bin/test-backend-ops test -o MUL_MAT_ID 2>&1 | grep -aE "FAIL|tests passed" | sort | uniq -c | head
$E $O build-rig/bin/llama-bench $M -p 4096 -n 0 -r 1 -b 2048 -ub 1024 >/dev/null 2>&1 # n-gram rows into the page cache
for v in old new new old; do [ $v = old ] && X="$O" || X="$L"; $E $X build-rig/bin/llama-bench $M -p 512,4096,8192 -n 0 -r 3 -b 2048 -ub 1024 2>/dev/null | grep "pp" | awk -F'|' -v v=$v '{print v, $(NF-2), $(NF-1)}'; done
P="build-rig/bin/llama-perplexity $M -b 1024 -c 8192 --chunks 2 -f"
timeout 600 $E $O $P $D/ru-wikipedia.txt -ub 512 --save-all-logits $K > /tmp/l8k0.log 2>&1; echo "== reference 0124, exit $?"
timeout 600 $E $L $P $D/ru-wikipedia.txt -ub 512 --kl-divergence-base $K --kl-divergence 2>&1 | grep -aE "Mean    KLD|Same top p:" | sed 's/^/new /'; rm -f $K
run() { l=$1; ub=$2; shift 2; $E KG_MTP_SKETCH=1 "$@" build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch $ub -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab213.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== $l"; for i in 1 2 3; do python3 $R/ppsrv.py $U 16000; done; python3 $R/head_test.py $U h | tail -1; python3 $R/longtest.py 24000 $U; python3 $R/turns.py $U 3000 2>&1 | head -4; python3 $R/edittest.py $U e src/llama-context.cpp | tail -4
  nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | paste -sd/; grep -aE "CUDA error|ASSERT|out of memory" /tmp/ab213.log | head -3; kill $(pgrep -x llama-server); wait $pid 2>/dev/null; }
run "0124" 128 $O
run "new, head uncropped" 128 $L KG_MTP_CROP=0
run "new" 128 $L
run "new, draft ubatch 256" 256 $L
echo QDONE
