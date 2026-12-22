R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
N=Mix-q4k.gguf; V=Mix-q4k-mtp-v3.gguf
srv() { # tag model nmax ctx env...
  t=$1; m=$2; n=$3; c=$4; shift 4
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 "$@" build-rig/bin/llama-server -m $Q/$m -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c $c -np 1 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max $n > /tmp/v3q.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 $R/head_test2.py http://127.0.0.1:8099 $t || grep -a "CUDA error" /tmp/v3q.log; nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd' '
  kill $pid; wait $pid 2>/dev/null
}



srv n1-rold $N 1 4096 KG_ROUTER_XREG=0; srv n1-rnew $N 1 4096 A=1; srv v3-n2-g90 $V 2 4096 KG_MTP_P_NEXT=0.9
D=/opt/llm/tmp/kld; MIX=$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
kld() { # tag ub env...
  t=$1; ub=$2; shift 2; echo "== $t $(date +%T)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_KLD_TOPK=40 KG_TARGET_SKETCH=0 "$@" build-rig/bin/llama-perplexity -m $MIX -ngl 99 -sm tensor -ts 50/50 -fa 1 -b 512 -c 2048 -ub $ub -f $D/mix2k.txt --chunks 6 -ot per_layer_token_embd=CPU --kl-divergence-base $D/mix72.bin --kl-divergence > $R/q-$t.log 2>&1
  grep -aE "PPL.Q./PPL|Mean    KLD|Same top p:|abort|ssert" $R/q-$t.log
}
kld old-ub2 2 KG_ROUTER_XREG=0 KG_HC_PRE_T2=0; kld new-ub2 2 A=1; kld new-ub3 3 A=1; kld new-ub1 1 A=1
echo QDONE
