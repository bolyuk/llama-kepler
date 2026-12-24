# A6: rounds without a draft after an unsure token. Log of p1 (head), pt (target) and acceptance for the simulation; then the price of a round without a draft
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; U=http://127.0.0.1:8099; R=/opt/llm/tmp/reuse
git checkout -q common/speculative.cpp; git apply $R/gate.diff || { echo "patch failed"; echo QDONE; exit 1; }
cmake --build build-rig --target llama-server -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
run() { l=$1; pm=$2; nt=$3; shift 3
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_GATE_LOG=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib "$@" \
  timeout -s KILL 600 build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -a q -c 32768 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-p-min $pm --host 127.0.0.1 --port 8099 > /tmp/ab180-$l.log 2>&1 &
  pid=$!; for i in $(seq 1 200); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 $R/head_test.py $U $l-short > /tmp/ab180-$l.txt; [ $nt -gt 0 ] && python3 $R/long_test.py $U $l-long $nt >> /tmp/ab180-$l.txt; grep -E "TOTAL" /tmp/ab180-$l.txt; grep -aE "CUDA error|ASSERT" /tmp/ab180-$l.log | head -3
  kill $pid; wait $pid 2>/dev/null; }
run base 0 1200
run allskip 0 0 KG_MTP_GATE_PT=2
run headonly 1.1 0
for l in allskip headonly base; do echo "$l: median ms by head/rows"; grep -a ^MTPG /tmp/ab180-$l.log | awk '{print $2"/"$3, $8/1000}' | sort -k1,1 -k2,2n | awk '{a[$1]=a[$1]" "$2; n[$1]++} END{for(k in a){split(a[k],v," "); print "  ", k, n[k], v[int(n[k]/2)+1]}}'; done
echo QDONE
