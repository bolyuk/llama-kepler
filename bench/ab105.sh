cd /opt/llm/llama.cpp-master; O=/opt/llm/tmp/prof90; mkdir -p $O
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/lib64"
for n in 40960 45056; do
  $E GGML_CUDA_DISABLE_GRAPHS=1 LD_PRELOAD=/opt/llm/tmp/kp/kprof3.so KPROF_OUT=$O/pp-$n.txt timeout 900 build-rig/bin/llama-bench $M -p $n -n 0 -r 1 --no-warmup -b 2048 -ub 1024 2>/dev/null | grep pp
done
nm -C --defined-only build-rig/bin/libggml-cuda.so > $O/nm.txt
python3 /opt/llm/tmp/reuse/proftop.py $O pp:40960:45056 4 24
echo QDONE
