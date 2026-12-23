cd /opt/llm/llama.cpp-master; D=/opt/llm/tmp/reuse/mmid
PATH=/opt/llm/cuda-11.8/bin:$PATH nvcc -O3 -DNDEBUG -use_fast_math -extended-lambda -std=c++17 -arch=sm_35 -w -Xptxas -v -I $D -I ggml/include -I ggml/src -I ggml/src/ggml-cuda $D/mmid2.cu -L build-rig/bin -lggml-cuda -lggml-base -o $D/mmid2.bin 2>&1 | c++filt | grep -E "error|Compiling entry|registers|stack" | sed 's/(char const.*//'
echo built; for d in 0 1; do CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$d LD_LIBRARY_PATH=build-rig/bin:/opt/llm/cuda-11.8/lib64 timeout 300 $D/mmid2.bin; done
