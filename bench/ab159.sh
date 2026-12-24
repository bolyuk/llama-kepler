# hc_post + norm in one kernel for prompt batches: KG_HC_FUSE_MAX=4 (old) against unlimited
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH
patch -p1 -N < /opt/llm/tmp/i8r/0110a.diff
cmake --build build-rig -j 8 --target llama-bench llama-perplexity llama-server 2>&1 | grep -E "error|Built target llama-(bench|server)"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
$E KG_HC_POST_DEBUG=1 build-rig/bin/llama-bench $M -p 1024 -n 0 -r 1 --no-warmup -b 2048 -ub 1024 2>&1 | grep hc_post: | sort | uniq -c | head -30
b() { l=$1; shift; $E "$@" build-rig/bin/llama-bench $M -p 4096 -n 0 -r 4 -b 2048 -ub 1024 2>/dev/null | grep pp | awk -F'|' -v l="$l" '{print l, $(NF-1)}'; }
for i in 1 2; do b old KG_HC_FUSE_MAX=4; b new KG_X=0; b new KG_X=0; b old KG_HC_FUSE_MAX=4; done
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/
echo QDONE
