# benches: indexer scores and top-k in decode at long context
cd /opt/llm/tmp/kp; export PATH=/opt/llm/cuda-11.8/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID
for f in idxdec topkdec; do nvcc -O3 -std=c++17 -arch=sm_35 -Wno-deprecated-gpu-targets $f.cu -o $f 2>&1 | grep -iE "error" | head; done
for d in 0 1; do for t in 1 2 3; do echo "== idxdec tokens $t"; ./idxdec $d $t 24640; done; ./idxdec $d 2 2112; done
for d in 0 1; do ./topkdec $d 24640 2 512; ./topkdec $d 12288 2 512 | head -10; ./topkdec $d 24640 1024 512 | head -10; done
echo QDONE
