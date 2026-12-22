#!/bin/bash
# quality of the gate/up experts of layers 0-23 (IQ4_XS as shipped, Q4_K from BF16) against Q8_0 from BF16; -ub 1, exact lm_head; -sm layer because -sm tensor cannot run part of the experts on the CPU
R=/opt/llm/tmp/reuse; D=/opt/llm/tmp/kld; Q=/opt/llm/models/qwen4; W=/opt/llm/tmp/i8r; cd /opt/llm/llama.cpp-master
MIX=$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf; X=$Q/bf16/exps-0-23.bin; REF=$Q/Mix-exps-q8ref.gguf; N=$Q/Mix-q4k.gguf
while pgrep -x exps-graft > /dev/null; do sleep 3; done
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_KLD_TOPK=40 KG_TARGET_SKETCH=0"
A="-ngl 99 -sm layer -ts 50/50 -fa 1 -b 512 -c 2048 -ub 1 -f $D/mix2k.txt --chunks 6"
G="-ot per_layer_token_embd=CPU"; C="-ot per_layer_token_embd=CPU,blk\.([0-9]|1[0-9]|2[0-3])\.ffn_(gate|up)_exps=CPU"
if [ ! -s $D/ref-exps.bin ]; then
  [ -s $REF ] || $W/exps-graft $MIX $X q8_0 $REF | tail -3
  echo "== REF $(date +%T)"; $E build-rig/bin/llama-perplexity -m $REF $A $C --save-all-logits $D/ref-exps.bin > $R/qref.log 2>&1; rc=$?; echo "rc=$rc $(date +%T)"
  grep -aE "Final|rror|abort|ssert|memory" $R/qref.log | grep -v common_fit | tail -5; [ $rc = 0 ] || { rm -f $D/ref-exps.bin; echo QDONE; exit 1; }
fi
kld() { echo "== $1 $(date +%T)"; $E build-rig/bin/llama-perplexity -m $2 $A $G --kl-divergence-base $D/ref-exps.bin --kl-divergence > $R/q-$1.log 2>&1; grep -aE "PPL.Q./PPL|Mean    KLD|Same top p:|TV dist|abort|ssert" $R/q-$1.log; nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/; }
kld iq4 $MIX
rm -f $REF; [ -s $N ] || $W/exps-graft $MIX $X q4_K $N | tail -1
kld q4k $N
df -h / | tail -1; echo QDONE
