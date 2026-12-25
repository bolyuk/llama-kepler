# sparse attention of prompt batches with the next cells loaded ahead; against 0121 (lib121)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; D=/opt/llm/tmp/kld; K=/opt/llm/tmp/l8k.kld
rm -rf /opt/llm/tmp/lib121; mkdir -p /opt/llm/tmp/lib121; cp -a build-rig/bin/*.so* /opt/llm/tmp/lib121/
git apply /opt/llm/tmp/pf122.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server llama-bench llama-perplexity test-backend-ops 2>&1 | grep -E " error|rror:|Built target llama-bench$"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0"
L="LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"; O="LD_LIBRARY_PATH=/opt/llm/tmp/lib121:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
for v in old new new old; do [ $v = old ] && X="$O" || X="$L"; $E $X build-rig/bin/llama-bench $M -p 4096,8192 -n 0 -r 2 -b 2048 -ub 1024 2>/dev/null | grep "pp" | awk -F'|' -v v=$v '{print v, $(NF-2), $(NF-1)}'; done
P="build-rig/bin/llama-perplexity $M -b 1024 -c 8192 --chunks 2 -f"
timeout 600 $E $O $P $D/ru-wikipedia.txt -ub 512 --save-all-logits $K > /tmp/l8k0.log 2>&1; echo "== reference 0121, exit $?"
timeout 600 $E $L $P $D/ru-wikipedia.txt -ub 512 --kl-divergence-base $K --kl-divergence 2>&1 | grep -aE "Mean    KLD|Same top p:" | sed 's/^/0122 /'
rm -f $K; nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd/
echo QDONE
