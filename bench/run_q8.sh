cd /opt/llm/tmp/moe2; export PATH=/opt/llm/cuda-11.8/bin:$PATH; T=/opt/llm/llama.cpp-master
nvcc -O3 -DNDEBUG -use_fast_math -extended-lambda -std=c++17 -arch=sm_35 -Xptxas -v -I $T/ggml/include -I $T/ggml/src -I $T/ggml/src/ggml-cuda -I . $1.cu -L $T/build-rig/bin -lggml-cuda -lggml-base -lcublas -lcublasLt -o $1 > $1.build 2>&1 || { grep -E "error" $1.build | head; exit 1; }
grep -A3 "q8r_t2" $1.build | grep -E "Function|Used|spill" | paste - - - | grep -o "_Z[^ ]*\|[0-9]* bytes spill stores\|Used [0-9]*" | paste - - - 
for d in 0 1; do CUDA_VISIBLE_DEVICES=$d CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=$T/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib timeout 300 ./$1; done; nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/
