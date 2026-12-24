cd /opt/llm/tmp/moe2; export PATH=/opt/llm/cuda-11.8/bin:$PATH; T=/opt/llm/llama.cpp-master
for m in ${*:-0 1 2 3 4}; do
nvcc -DMIX=$m -O3 -DNDEBUG -use_fast_math -extended-lambda -std=c++17 -arch=sm_35 -Xptxas -v -I $T/ggml/include -I $T/ggml/src -I $T/ggml/src/ggml-cuda -I . mix.cu -L $T/build-rig/bin -lggml-cuda -lggml-base -lcublas -lcublasLt -o mix$m > mix$m.build 2>&1 || { grep -E "error" mix$m.build | head; exit 1; }
grep -A3 -E "kx_(glu|down)|q8r_t2_multiILi4ELi4ELi2ELi4ELi2ELb1" mix$m.build | grep -E "Used|spill" | grep -oE "Used [0-9]*|[0-9]* bytes spill stores" | paste -sd' '
done
for d in 0 1; do for m in ${*:-0 1 2 3 4}; do CUDA_VISIBLE_DEVICES=$d CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=$T/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib timeout 300 ./mix$m; done; done | sort -s -k3,4 | cut -c1-110
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/
echo QDONE
