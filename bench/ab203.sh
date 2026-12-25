# where the time of a prompt goes with 0121: kernels (kprof3) and cuBLAS (gemmprof). Difference of two lengths = 4096 tokens in 1024-token batches at depth ~4k-8k
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; O=/opt/llm/tmp/prof/pp; mkdir -p $O; rm -f $O/*
cmake --build build-rig -j4 --target llama-server llama-bench llama-perplexity test-backend-ops 2>&1 | grep -E " error|rror:|Built target llama-bench$"
A="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU -ub 1024 -b 4096 -n 0 -r 1 --no-warmup"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
for p in 4096 8192; do
  $E LD_PRELOAD=/opt/llm/tmp/kp/kprof3.so GGML_CUDA_DISABLE_GRAPHS=1 KPROF_OUT=$O/pp-$p.txt timeout 600 build-rig/bin/llama-bench $A -p $p 2>&1 | grep -E "pp$p" | cut -c1-200
  $E LD_PRELOAD=/opt/llm/tmp/kp/gemmprof.so timeout 600 build-rig/bin/llama-bench $A -p $p > $O/gemm-$p.txt 2>&1; grep "pp$p" $O/gemm-$p.txt | awk -F'|' '{print "gemmprof run", $(NF-1)}'
done
nm -C --defined-only build-rig/bin/libggml-cuda.so > $O/nm.txt; head -2 $O/pp-4096.txt
echo QDONE
