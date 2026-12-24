cd /opt/llm/tmp/hcsplit; export PATH=/opt/llm/cuda-11.8/bin:$PATH; T=/opt/llm/llama.cpp-master
nvcc -O3 -DNDEBUG -use_fast_math -extended-lambda -std=c++17 -arch=sm_35 -Xptxas -v -I $T/ggml/include -I $T/ggml/src -I $T/ggml/src/ggml-cuda -I . $1.cu -L $T/build-rig/bin -lggml-cuda -lggml-base -lcublas -lcublasLt -o $1 > $1.build 2>&1 || { grep -E "error" $1.build | head; exit 1; }
grep -A2 "hc_fused\|site_" $1.build | grep -E "Used" | sort | uniq -c
for d in 0 1; do CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$d LD_LIBRARY_PATH=$T/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib timeout 280 ./$1; done
