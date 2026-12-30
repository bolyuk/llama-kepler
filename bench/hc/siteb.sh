cd /opt/llm/tmp/c2; export PATH=/opt/llm/cuda-11.8/bin:$PATH; T=/opt/llm/llama.cpp-master
for nc in ${NCS:-2 3}; do python3 ${MK:-mksiteb.py} $T/ggml/src/ggml-cuda/kepler-gemv.cu siteadr.cu siteb$nc.cu $nc || exit 1
nvcc -O3 -DNDEBUG -use_fast_math -extended-lambda -std=c++17 -arch=sm_35 -w -Xptxas -v -I $T/ggml/include -I $T/ggml/src -I $T/ggml/src/ggml-cuda -I . siteb$nc.cu -L $T/build-rig/bin -lggml-cuda -lggml-base -lcublas -o siteb$nc > siteb$nc.build 2>&1 || { grep -E "error" siteb$nc.build | head; exit 1; }
c++filt < siteb$nc.build | grep -A4 -E "Compiling entry.*hc_site_[a-z0-9]*<" | grep -oE "hc_site_[a-z0-9]*<[^>]*>|[0-9]+ registers|spill stores: [1-9][0-9]*|[1-9][0-9]* bytes cumulative stack" | uniq | paste -sd' ' | sed 's/ hc_site/\nhc_site/g'
CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=$T/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib timeout 200 ./siteb$nc; echo exit $?; done; nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/
