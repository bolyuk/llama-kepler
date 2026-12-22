#!/bin/bash
# KLD of the default build against the same model with the lossy paths off (0061 router F16, 0062 target sketch).
# mix2k: 6 chunks of 2048 (en, ru, code), 1023 scored tokens each. deep: 1 chunk of 10240 (ru), scored from 5120 on.
D=/opt/llm/tmp/kld; R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0"
L="KG_ROUTER_F16=0 KG_TARGET_SKETCH=0"
while ! grep -q HEADDONE $R/head.log; do sleep 5; done
if [ ! -s $D/deep-ru.txt ]; then
  $E build-rig/bin/llama-server -m $Q/q4mini-8L.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 512 -np 1 --port 8099 > /tmp/kld.srv.log 2>&1 &
  pid=$!; for i in $(seq 1 240); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 $R/kld_prep.py http://127.0.0.1:8099 $D || { tail -5 /tmp/kld.srv.log; kill $pid; exit 1; }
  kill $pid; wait $pid 2>/dev/null
fi
P="build-rig/bin/llama-perplexity -m $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -b 512"
base() { echo "== BASE $1 $(date +%T)"; f=$1; shift; $E $L $P "$@" --save-all-logits $D/$f.bin 2>&1 | grep -aE "^\[1\]|Final|rror|abort|^\[" ; }
kld()  { echo "== KLD $1 | $2 | ${*:3} $(date +%T)"; f=$1; v=$2; shift 2; $E $v $P "$@" --kl-divergence-base $D/$f.bin --kl-divergence 2>&1 | grep -aE "^ +[0-9]+ |Mean|Same|KLD|rror|abort"; }
base mix -f $D/mix2k.txt -c 2048 --chunks 6 -ub 1
kld mix "$L" -c 2048 -ub 1                        # repeat: must be ~0
kld mix "$L KG_Q8R_MULTI=0" -c 2048 -ub 1         # noise floor: another summation order
kld mix "KG_ROUTER_F16=1 KG_TARGET_SKETCH=0" -c 2048 -ub 1
kld mix "KG_ROUTER_F16=0 KG_TARGET_SKETCH=1" -c 2048 -ub 1
kld mix "KG_ROUTER_F16=1" -c 2048 -ub 1           # default build
kld mix "KG_ROUTER_F16=1" -c 2048 -ub 2
kld mix "KG_ROUTER_F16=1 KG_HC_BARRIER=0" -c 2048 -ub 2
kld mix "$L" -c 2048 -ub 2
kld mix "$L" -c 2048 -ub 512
kld mix "KG_ROUTER_F16=1" -c 2048 -ub 512
rm -f $D/mix.bin
base deep -f $D/deep-ru.txt -c 10240 --chunks 1 -ub 1
kld deep "$L KG_Q8R_MULTI=0" -c 10240 -ub 1
kld deep "KG_ROUTER_F16=1" -c 10240 -ub 1
rm -f $D/deep.bin
echo KLDDONE
