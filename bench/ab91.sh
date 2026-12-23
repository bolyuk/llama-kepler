sed -n '1,/^O=/p' /opt/llm/tmp/i8r/ab85.sh | grep -v '^O=' > /tmp/srv85.sh; sed -i 's/ --host 127/ $XARGS --host 127/' /tmp/srv85.sh; . /tmp/srv85.sh
XARGS="-ub 4 -b 4"
srv r32 1 8192 "lp_test" KG_HC_FUSE=0 KG_ROUTER_F16_LOAD=0
srv r16 1 8192 "lp_test" KG_HC_FUSE=0
echo "== r32 r16"; python3 $R/lp_cmp.py r32 r16
Q8="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"
XARGS="$Q8"; srv s8 1 32768 "lp_deep"; srv s8d 1 32768 "lp_deep" GGML_CUDA_FA_SPARSE=0
XARGS=""; srv s16 1 32768 "lp_deep"; srv s16d 1 32768 "lp_deep" GGML_CUDA_FA_SPARSE=0
for p in "s8 s8d" "s16 s16d" "s16 s8"; do echo "== $p"; python3 $R/lp_cmp.py $p; done
D=/opt/llm/tmp/kld; MIX=$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
kld() { # tag ub args
  t=$1; ub=$2; shift 2; echo "== $t $(date +%T)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_KLD_TOPK=40 KG_TARGET_SKETCH=0 build-rig/bin/llama-perplexity -m $MIX -ngl 99 -sm tensor -ts 50/50 -fa 1 -b 512 -c 2048 -ub $ub -f $D/mix2k.txt --chunks 6 -ot per_layer_token_embd=CPU --kl-divergence-base $D/mix72.bin --kl-divergence "$@" > $R/q-$t.log 2>&1
  grep -aE "PPL.Q./PPL|Mean    KLD|Same top p:|abort|ssert" $R/q-$t.log
}
kld f16-ub2 2; kld q8-ub2 2 -ctk q8_0 -ctv q8_0; kld f16-ub512 512; kld q8-ub512 512 -ctk q8_0 -ctv q8_0
echo QDONE
