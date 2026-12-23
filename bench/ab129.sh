# split SGEMMs with the tuned kernel for the leftover rows; where the time of the SGEMMs goes with and without the split
cd /opt/llm/llama.cpp-master; Q=/opt/llm/models/qwen4; export PATH=/opt/llm/cuda-11.8/bin:$PATH; C=/opt/llm/cuda-11.8/targets/x86_64-linux; O=/opt/llm/tmp/kp
git checkout -q ggml common tools && git apply /tmp/gemmsplit.diff && cmake --build build-rig --target llama-bench llama-server llama-cli llama-perplexity -j 4 2>&1 | grep -E "error|Built target llama-server$"
python3 /opt/llm/tmp/reuse/spillgate.py build-rig/bin/libggml-cuda.so /tmp/spill-baseline.txt
g++ -O2 -std=c++17 -shared -fPIC -I$C/include $O/gemmprof.cpp -o $O/gemmprof.so -L$C/lib -lcudart -ldl
export LD_LIBRARY_PATH=$C/lib; E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0"; M=$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
A="-ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU"
b() { v=$1; shift; $E KG_GEMM_SPLIT=$v build-rig/bin/llama-bench -m $M $A -b 4096 -n 0 -r 2 "$@" 2>/dev/null | grep pp4096 | sed 's/.*pp4096/pp4096/'; }
for i in 1 2; do for v in 0 1; do echo split $v; b $v -ub 1024 -p 4096; done; done
for v in 0 1; do echo prof split $v; $E KG_GEMM_SPLIT=$v LD_PRELOAD=$O/gemmprof.so build-rig/bin/llama-bench -m $M $A -b 4096 -n 0 -r 1 --no-warmup -ub 1024 -p 8192 2>&1 | grep -E "^GEMM (dev . m +(256|260) |total)"; done
echo QDONE
