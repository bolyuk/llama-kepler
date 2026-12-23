# down experts of layers 24-39: Q5_K (production) and Q4_K with the importance matrix, KLD against the same model with Q8_0 there
R=/opt/llm/tmp/reuse; D=/opt/llm/tmp/kld; Q=/opt/llm/models/qwen4; W=/opt/llm/tmp/i8r; cd /opt/llm/llama.cpp-master
MIX=$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf; T=$Q/tmp-down.gguf; X=$Q/bf16/down-24-39.bin; I=$Q/bf16/imatrix_unsloth.gguf
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_KLD_TOPK=40 KG_TARGET_SKETCH=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib"
A="-ngl 99 -sm layer -ts 50/50 -fa 1 -b 512 -c 2048 -ub 1 -f $D/mix2k.txt --chunks 6 -ot per_layer_token_embd=CPU"
kld() { echo "== $1 $(date +%T)"; $E build-rig/bin/llama-perplexity -m $2 $A --kl-divergence-base $D/ref-down.bin --kl-divergence > $R/q-$1.log 2>&1; grep -aE "PPL.Q./PPL|Mean    KLD|Same top p:|TV dist|abort|ssert|out of memory" $R/q-$1.log; nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/; }
echo "identical blocks with the matrix (source check)"; $W/exps-graft $MIX $X q5_K - $I | head -2
echo "== make Q8_0"; $W/exps-graft $MIX $X q8_0 $T | tail -2; df -h / | tail -1
echo "== reference $(date +%T)"; $E build-rig/bin/llama-perplexity -m $T $A --save-all-logits $D/ref-down.bin > $R/q-refdown.log 2>&1; ls -la $D/ref-down.bin; grep -aE "abort|ssert|out of memory" $R/q-refdown.log | head -3; rm -f $T
kld q5down $MIX
echo "== make Q4_K"; $W/exps-graft $MIX $X q4_K $T $I | tail -2
kld q4down-im $T; rm -f $T
df -h / | tail -1; echo QDONE
