# requests with tools: candidates from the device top-M (prefilter) against all 250k logits; drafts at temperature 0.7; whole production config KLD
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH
git checkout -q common tools && git apply /tmp/all3.diff && cmake --build build-rig --target llama-server llama-bench llama-cli llama-perplexity -j 4 2>&1 | grep -E "error|Built target llama-server$"
eval "$(sed -n '/^R=/p;/^srvm()/,/^}/p' /opt/llm/tmp/i8r/ab117.sh | sed 's/--spec-draft-n-max $n/--spec-draft-n-max $n $SA/')"; S=Mix-q4k.gguf; V=Mix-q4k-mtp-v3.gguf
srvm hyst $V 2; GT_THINK=1 srvm hyst-think $V 2; srvm hyst.75 $V 2 KG_MTP_ADAPT=0.75,0.65
export GT_TOOLS=1; srvm tools-old $S 1 LLAMA_SAMPLING_PREFILTER=0; srvm tools-new $S 1
export GT_TEMP=0.7; srvm tools-old-t07 $S 1 LLAMA_SAMPLING_PREFILTER=0; srvm tools-new-t07 $S 1; unset GT_TOOLS
srvm t07-stock-1 $S 1
srvm t07-v3-adapt $V 2
SA='--spec-draft-sampling probabilistic'; srvm t07-stock-1-prob $S 1; srvm t07-v3-adapt-prob $V 2; SA=
unset GT_TEMP
Q=/opt/llm/models/qwen4; D=/opt/llm/tmp/kld; B=/tmp/deep16.kld; M=$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0"
p() { t=$1; shift; echo "== $t $(date +%T)"; $E "$@" > /tmp/q-$t.log 2>&1; grep -aE "PPL.Q./PPL|Mean    KLD|Same top p:|ssert|CUDA error|Final" /tmp/q-$t.log; }
C="build-rig/bin/llama-perplexity -m $M -ngl 99 -sm tensor -ts 50/50 -fa 1 -ot per_layer_token_embd=CPU -b 1024 -ub 512 -c 16384 --chunks 1 -f $D/code-py-cpp.txt --kl-divergence-base $B"
X="KG_TARGET_SKETCH=0 KG_AR_BFP=0 KG_QSA_PP=0 KG_QSA_INDEX=0"
p exact $X $C -ctk f16 -ctv f16
p exact-q8kv $X $C -ctk q8_0 -ctv q8_0 --kl-divergence
p production KG_Q8R_EXACT=0 $C -ctk q8_0 -ctv q8_0 --kl-divergence
rm -f $B
echo QDONE
