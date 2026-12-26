# A36: ready-made KeplerAs SGEMM kernels against cuBLAS on prompt shapes (bench/kas/kasbench.cpp)
C=/opt/llm/cuda-11.8; export CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=$C/targets/x86_64-linux/lib; cd /opt/llm/tmp/i8r
g++ -O2 -std=c++14 -I$C/targets/x86_64-linux/include kasbench.cpp -o kasbench -L$C/targets/x86_64-linux/lib -lcudart -lcublas -lcuda -L/usr/lib/x86_64-linux-gnu -lpthread -ldl 2>&1 | grep -E "error|undefined" | head
./kasbench /opt/llm/kepleras/SGEMM/TN; echo QDONE
