#!/bin/bash
# what a top-k 40 sampler sees: total variation distance to the exact lm_head
D=/opt/llm/tmp/kld; R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
while ! grep -q AB73DONE $R/ab73.log; do sleep 5; done
PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-perplexity -j 3 > $R/buildtv.log 2>&1 || { grep -a error $R/buildtv.log; echo TVDONE; exit 1; }
for c in "1 KG_TARGET_SKETCH=0" "2 KG_TARGET_SKETCH=0" "1 KG_TSK_IL=0 KG_TSK_UB=0 KG_TSK_T=16" "1 KG_TSK_UB=1 KG_TSK_T=64" "1 KG_TSK_UB=0 KG_TSK_T=64" "1 KG_TSK_UB=1 KG_TSK_T=32"; do
  set -- $c; ub=$1; shift
  echo "== ub $ub $* $(date +%T)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_KLD_TOPK=40 "$@" build-rig/bin/llama-perplexity -m $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -b 512 -c 2048 -ub $ub --kl-divergence-base $D/mix72.bin --kl-divergence 2>&1 | grep -aE "Mean PPL.Q|Mean    KLD|Same|TV dist|rror|abort"
done
echo TVDONE
