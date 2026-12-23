# prefill: expert kernel threshold and a kernel profile of the difference between 2 and 6 batches of 1024
cd /opt/llm/llama.cpp-master
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/lib64"
for m in 256 1024 256; do echo "== id_max $m"; $E KG_ID_GEMV_MAX=$m build-rig/bin/llama-bench $M -p 512 -n 0 -r 3 -ub 512 2>/dev/null | grep pp; $E KG_ID_GEMV_MAX=$m build-rig/bin/llama-bench $M -p 4096 -n 0 -r 2 -b 2048 -ub 1024 2>/dev/null | grep pp; done
O=/opt/llm/tmp/prof89; mkdir -p $O
for n in 2048 6144; do
  $E GGML_CUDA_DISABLE_GRAPHS=1 LD_PRELOAD=/opt/llm/tmp/kp/kprof3.so KPROF_OUT=$O/pp-$n.txt timeout 900 build-rig/bin/llama-bench $M -p $n -n 0 -r 1 -b 2048 -ub 1024 2>/dev/null | grep pp
done
nm -C --defined-only build-rig/bin/libggml-cuda.so > $O/nm.txt
python3 /opt/llm/tmp/reuse/proftop.py $O pp:2048:6144 4 32
for d in 0 1; do CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$d LD_LIBRARY_PATH=build-rig/bin:/opt/llm/cuda-11.8/lib64 timeout 300 /opt/llm/tmp/reuse/mmid/mmid2.bin; done
echo QDONE
