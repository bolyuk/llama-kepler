cd /opt/llm/tmp/hcsplit; export PATH=/opt/llm/cuda-11.8/bin:$PATH; T=/opt/llm/llama.cpp-master
nvcc -O3 -DNDEBUG -use_fast_math -extended-lambda -std=c++17 -arch=sm_35 -Xptxas -v -I $T/ggml/include -I $T/ggml/src -I $T/ggml/src/ggml-cuda -I . $1.cu -L $T/build-rig/bin -lggml-cuda -lggml-base -lcublas -lcublasLt -o $1 > $1.build 2>&1 || { grep -E "error" $1.build | head; exit 1; }
grep -A3 "hc_split\|hc_fused\|hc_site" $1.build | grep -E "Used|spill" | sort | uniq -c
CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=$T/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib timeout 200 ./$1; echo exit $?; nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/
