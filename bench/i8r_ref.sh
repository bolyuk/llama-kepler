#!/bin/bash
# damage of coarser dense scales against a reference with BF16 dense weights (all else equal, exact lm_head, -ub 1)
R=/opt/llm/tmp/reuse; D=/opt/llm/tmp/kld; Q=/opt/llm/models/qwen4; W=/opt/llm/tmp/i8r; cd /opt/llm/llama.cpp-master
while pgrep -f "[i]8r_kld.sh" > /dev/null; do sleep 5; done
MIX=$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf; ST="$Q/bf16/dense-bf16.safetensors $W/index.txt"; P5=$Q/Mix-33G-mtp-v5.gguf; REF=$Q/Mix-33G-dense-bf16.gguf
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_KLD_TOPK=40 KG_TARGET_SKETCH=0"
A="-ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -b 512 -c 2048 -ub 1"
if [ ! -s $D/ref-bf16.bin ]; then
  [ -s $REF ] || $W/dense-graft $MIX $ST bf16 $REF || { echo REFDONE; exit 1; }
  echo "== REF $(date +%T)"; $E build-rig/bin/llama-perplexity -m $REF $A -f $D/mix2k.txt --chunks 6 --save-all-logits $D/ref-bf16.bin > $R/ref.log 2>&1; echo "rc=$?"; grep -aE "Final|rror|abort|memory" $R/ref.log | grep -v common_fit | tail -5
fi
kld() { echo "== $1 $(date +%T)"; $E build-rig/bin/llama-perplexity -m $2 $A --kl-divergence-base $D/ref-bf16.bin --kl-divergence > $R/ref-$1.log 2>&1; grep -aE "PPL.Q./PPL|Mean    KLD|Same top p:|TV dist|abort" $R/ref-$1.log; }
for v in "$@"; do
  case $v in
    ref) kld ref $REF ;;
    q8)  kld q8 $MIX ;;
    *)   $W/dense-graft $MIX $ST ${v%%:*} $P5 $([[ $v == *:* ]] && echo ${v#*:}) && kld $v $P5 ;;
  esac
done
echo REFDONE
