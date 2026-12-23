# Q4_K gate/up experts of layers 0-23 with the importance matrix of the production file (unsloth): KLD against the Q8_0-expert reference
bash /opt/llm/tmp/i8r/ab132b.sh | sed 's/^QDONE$/part 1 done/'
R=/opt/llm/tmp/reuse; D=/opt/llm/tmp/kld; Q=/opt/llm/models/qwen4; W=/opt/llm/tmp/i8r; cd /opt/llm/llama.cpp-master
MIX=$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf; N=$Q/Mix-q4k-im.gguf
ls -la $D/ref-exps.bin
$W/exps-graft $MIX $Q/bf16/exps-0-23.bin q4_K $N $Q/bf16/imatrix_unsloth.gguf | tail -5
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_KLD_TOPK=40 KG_TARGET_SKETCH=0"
A="-ngl 99 -sm layer -ts 50/50 -fa 1 -b 512 -c 2048 -ub 1 -f $D/mix2k.txt --chunks 6"; G="-ot per_layer_token_embd=CPU"
kld() { echo "== $1 $(date +%T)"; $E build-rig/bin/llama-perplexity -m $2 $A $G --kl-divergence-base $D/ref-exps.bin --kl-divergence > $R/q-$1.log 2>&1; grep -aE "PPL.Q./PPL|Mean    KLD|Same top p:|TV dist|abort|ssert" $R/q-$1.log; nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/; }
kld iq4 $MIX
kld q4k-im $N
df -h / | tail -1; echo QDONE
