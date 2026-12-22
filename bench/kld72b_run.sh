#!/bin/bash
# target sketch: unbiased scale (KG_TSK_UB) and more candidates; then speed per variant
D=/opt/llm/tmp/kld; R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-bench llama-server llama-cli llama-speculative-simple llama-perplexity -j 3 > $R/build72.log 2>&1 || { grep -a error $R/build72.log; echo KLD72BDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0"
M="-m $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1"
kld() { echo "== KLD $1 | ub $2 $(date +%T)"; $E $1 build-rig/bin/llama-perplexity $M -b 512 -c 2048 -ub $2 --kl-divergence-base $D/mix72.bin --kl-divergence 2>&1 | grep -aE "^ +[0-9]+ |Mean PPL|Mean    KLD|Maximum|99.0%|Median|Same|rror|abort"; }
kld "KG_TSK_UB=1 KG_TSK_T=64" 1
kld "KG_TSK_UB=1 KG_TSK_T=256" 1
kld "KG_TSK_UB=0 KG_TSK_T=256" 1
kld "KG_TSK_UB=1 KG_TSK_T=128" 1
for v in "KG_TSK_IL=0 KG_TSK_T=16" "KG_TSK_T=64" "KG_TSK_T=128" "KG_TSK_T=256" "KG_TARGET_SKETCH=0" "KG_TSK_T=256" "KG_TSK_T=128" "KG_TSK_T=64" "KG_TSK_IL=0 KG_TSK_T=16"; do
  echo "== bench $v"; $E $v build-rig/bin/llama-bench $M -p 2,3 -n 128 -r 5 2>/dev/null | grep -E "tg128|pp[23] " | awk -F'|' '{print $(NF-2), $(NF-1)}'
done
echo KLD72BDONE
