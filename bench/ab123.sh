# share of the cuBLAS SGEMMs in a long prompt: two lengths, the difference is 4096 tokens at depth ~16k in 1024-token batches
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8/targets/x86_64-linux; O=/opt/llm/tmp/kp
PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-server llama-bench llama-cli llama-perplexity -j 4 2>&1 | grep -E "error|Built target llama-server$"
g++ -O2 -std=c++17 -shared -fPIC -I$C/include $O/gemmprof.cpp -o $O/gemmprof.so -L$C/lib -lcudart -ldl || exit 1
A="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU -ub 1024 -b 4096 -n 0 -r 1 --no-warmup"
export LD_LIBRARY_PATH=$C/lib; E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0"
for p in 16384 20480; do echo "prompt $p"; $E LD_PRELOAD=$O/gemmprof.so build-rig/bin/llama-bench $A -p $p 2>&1 | grep -aE "^GEMM|pp$p|rror"; done
echo QDONE
