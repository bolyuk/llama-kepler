sed -n '1,/^O=/p' /opt/llm/tmp/i8r/ab85.sh | grep -v '^O=' > /tmp/srv85.sh; sed -i 's/ --host 127/ $XARGS --host 127/' /tmp/srv85.sh; . /tmp/srv85.sh
D=/opt/llm/tmp/kld; MIX=$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
kld() { # tag base ub args
  t=$1; b=$2; ub=$3; shift 3; echo "== $t $(date +%T)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_KLD_TOPK=40 KG_TARGET_SKETCH=0 build-rig/bin/llama-perplexity -m $MIX -ngl 99 -sm tensor -ts 50/50 -fa 1 -b 512 -c 2048 -ub $ub -f $D/mix2k.txt --chunks 6 -ot per_layer_token_embd=CPU --kl-divergence-base $D/$b.bin --kl-divergence "$@" > $R/q-$t.log 2>&1
  grep -aE "Mean ln|Mean    KLD|Same top p:|abort|ssert" $R/q-$t.log
}
srv r32 1 8192 "lp_test" KG_HC_FUSE=0 KG_ROUTER_F16_LOAD=0
srv r16 1 8192 "lp_test" KG_HC_FUSE=0
echo "== r32 r16"; python3 $R/lp_cmp.py r32 r16
kld q8k mix72 512 -ctk q8_0; kld q8v mix72 512 -ctv q8_0
kld bf-f16 ref-bf16 512; kld bf-q8 ref-bf16 512 -ctk q8_0 -ctv q8_0
echo QDONE
