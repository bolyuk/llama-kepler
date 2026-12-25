# hyper-connections of a prompt split over the cards by tokens; everything from one binary by environment, KG_HC_SPLIT=0 is 0128
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; D=/opt/llm/tmp/kld; K=/opt/llm/tmp/l8k.kld
git checkout -q -- . ; git apply /opt/llm/tmp/pf129.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server llama-bench llama-perplexity test-backend-ops 2>&1 | grep -E " error|rror:|Built target llama-bench$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
O="KG_HC_SPLIT=0 KG_HC_PRE_BATCH=0"
for o in DSV4_HC_PRE DSV4_HC_POST; do $E build-rig/bin/test-backend-ops test -o $o 2>&1 | grep -aE "FAIL|tests passed" | sort | uniq -c | head -5; done
$E $O build-rig/bin/llama-bench $M -p 4096 -n 0 -r 1 -b 2048 -ub 1024 >/dev/null 2>&1
b() { l=$1; shift; $E "$@" build-rig/bin/llama-bench $M -p 4096 -n 0 -r 3 -b 2048 -ub 1024 2>/tmp/ab220.err | grep "pp" | awk -F'|' -v v="$l" '{print v, $(NF-2), $(NF-1)}'; grep -aE "ASSERT|ABORT|error" /tmp/ab220.err | head -3; }
b old $O; b "split" KG_HC_SPLIT=256; b "split, whole sums" KG_HC_SPLIT_RS=0; b "split, FP32 halves" KG_HC_SPLIT_WIRE=0; b "only hc_pre" KG_HC_SPLIT=0; b "split" KG_HC_SPLIT=256; b old $O
P="build-rig/bin/llama-perplexity $M -b 1024 -c 8192 --chunks 2 -f"
timeout 600 $E $O $P $D/ru-wikipedia.txt -ub 512 --save-all-logits $K > /tmp/l8k0.log 2>&1; echo "== reference 0128, exit $?"
k() { l=$1; shift; timeout 600 $E "$@" $P $D/ru-wikipedia.txt -ub 512 --kl-divergence-base $K --kl-divergence 2>&1 | grep -aE "Mean    KLD|Median  KLD|Same top p:|ASSERT" | sed "s/^/$l /"; }
k "only hc_pre" KG_HC_SPLIT=0; k "FP32 halves" KG_HC_SPLIT_WIRE=0; k "split" KG_HC_SPLIT=256; k "old, sums as int16 off" $O KG_AR_BFP=0; rm -f $K
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/
echo QDONE
