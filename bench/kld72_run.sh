#!/bin/bash
# target lm_head sketch: contiguous vs interleaved candidate blocks (KG_TSK_IL), candidates per block (KG_TSK_T)
D=/opt/llm/tmp/kld; R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
while ! grep -q PROFDONE $R/prof.log; do sleep 5; done
PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-bench llama-server llama-cli llama-speculative-simple llama-perplexity -j 3 > $R/build72.log 2>&1 || { tail -20 $R/build72.log; echo KLD72DONE; exit 1; }
cuobjdump() { /opt/llm/cuda-11.8/bin/cuobjdump "$@"; }
cuobjdump --dump-resource-usage build-rig/bin/libggml-cuda.so 2>/dev/null | grep -A1 "kgs2_score_bp" | grep -oE "kgs2_score_bp[A-Za-z0-9_]{0,12}|REG:[0-9]+|STACK:[0-9]+|LOCAL:[0-9]+" | paste -sd' '
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0"
P="build-rig/bin/llama-perplexity -m $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -b 512 -c 2048"
echo "== BASE $(date +%T)"; $E KG_TARGET_SKETCH=0 $P -f $D/mix2k.txt --chunks 6 -ub 1 --save-all-logits $D/mix72.bin 2>&1 | grep -aE "Final|rror"
kld() { echo "== KLD $1 | ub $2 $(date +%T)"; $E $1 $P -ub $2 --kl-divergence-base $D/mix72.bin --kl-divergence 2>&1 | grep -aE "^ +[0-9]+ |Mean PPL|Mean    KLD|Maximum|99.0%|Median|Same|rror|abort"; }
kld "KG_TSK_IL=1 KG_TSK_T=16" 1
kld "KG_TSK_IL=1 KG_TSK_T=64" 1
kld "KG_TSK_IL=1 KG_TSK_T=32" 1
kld "KG_TSK_IL=0 KG_TSK_T=16" 1
kld "KG_TSK_IL=1 KG_TSK_T=16" 2
echo KLD72DONE
