sed -n '1,/^O=/p' /opt/llm/tmp/i8r/ab85.sh | grep -v '^O=' > /tmp/srv85.sh; sed -i 's/ --host 127/ $XARGS --host 127/' /tmp/srv85.sh; . /tmp/srv85.sh
for n in 54 98; do cat > $R/lt$n.py <<P
import subprocess, sys
subprocess.run([sys.executable, "/opt/llm/tmp/reuse/longtest.py", "${n}000", sys.argv[1]])
P
done
Q8="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"; MM="--mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024"
XARGS="$Q8 $MM"; srv c100 1 102400 "img1 lt98 img1 state_test vary"
XARGS="$Q8"; srv w0 1 57344 "lt54" KG_TOPK_WIDE=0; srv w1 1 57344 "lt54"
D=/opt/llm/tmp/kld; MIX=$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
kld() { # tag base ub args
  t=$1; b=$2; ub=$3; shift 3; echo "== $t $(date +%T)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_KLD_TOPK=40 KG_TARGET_SKETCH=0 build-rig/bin/llama-perplexity -m $MIX -ngl 99 -sm tensor -ts 50/50 -fa 1 -b 512 -c 2048 -ub $ub -f $D/mix2k.txt --chunks 6 -ot per_layer_token_embd=CPU --kl-divergence-base $D/$b.bin --kl-divergence "$@" > $R/q-$t.log 2>&1
  grep -aE "Mean ln|Mean    KLD|Same top p:|abort|ssert" $R/q-$t.log
}
kld r16-f16-512 mix72 512; kld r16-q8-512 ref-bf16 512 -ctk q8_0 -ctv q8_0; kld r16-q8-2 mix72 2 -ctk q8_0 -ctv q8_0
echo QDONE
