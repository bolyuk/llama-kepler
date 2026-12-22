#!/bin/bash
# A/B on the server (6 prompts x 256 tokens, warm round): KG_EH_WIDE (0073), KG_AR_FMT=1 (FP16 wire); then KLD of FP16 wire
R=/opt/llm/tmp/reuse; D=/opt/llm/tmp/kld; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
while ! grep -q KLD72BDONE $R/kld72b.log; do sleep 5; done
PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-bench llama-server llama-cli llama-speculative-simple llama-perplexity -j 3 > $R/build73.log 2>&1 || { grep -a error $R/build73.log; echo AB73DONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1"
M="-m $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1"
srv() { # tag nmax env...
  t=$1; n=$2; shift 2
  $E "$@" build-rig/bin/llama-server $M -c 4096 -np 1 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max $n > /tmp/ab73.srv.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 $R/head_test.py http://127.0.0.1:8099 $t || tail -5 /tmp/ab73.srv.log
  kill $pid; wait $pid 2>/dev/null
}
srv eh0 1 KG_EH_WIDE=0; srv eh1 1 KG_EH_WIDE=1; srv eh1-f16 1 KG_EH_WIDE=1 KG_AR_FMT=1
srv eh1-f16 1 KG_EH_WIDE=1 KG_AR_FMT=1; srv eh1 1 KG_EH_WIDE=1; srv eh0 1 KG_EH_WIDE=0
echo "== KLD FP16 wire, exact lm_head $(date +%T)"
$E KG_TARGET_SKETCH=0 KG_AR_FMT=1 build-rig/bin/llama-perplexity $M -b 512 -c 2048 -ub 1 --kl-divergence-base $D/mix72.bin --kl-divergence 2>&1 | grep -aE "^ +[0-9]+ |Mean PPL|Mean    KLD|Maximum|99.0%|Median|Same|rror|abort"
echo AB73DONE
