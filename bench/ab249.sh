# A35: limit of one Strassen-Winograd level on prompt shapes (bench/kas/strassen.cpp)
C=/opt/llm/cuda-11.8; export CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=$C/targets/x86_64-linux/lib; cd /opt/llm/tmp/i8r
g++ -O2 -std=c++14 -I$C/targets/x86_64-linux/include strassen.cpp -o strassen -L$C/targets/x86_64-linux/lib -lcudart -lcublas -lcuda -L/usr/lib/x86_64-linux-gnu -lpthread -ldl 2>&1 | grep -E "error|undefined" | head
./strassen; echo QDONE
