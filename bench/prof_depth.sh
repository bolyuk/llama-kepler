#!/bin/bash
# kernel profile of plain decode at depth 0 and D (default 16384); the difference of two lengths drops the prefill. See prof_run.sh.
D=${1:-16384}; O=/opt/llm/tmp/prof/depth; mkdir -p $O; cd /opt/llm/llama.cpp-master
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50"
E="env LD_PRELOAD=/opt/llm/tmp/kp/kprof3.so GGML_CUDA_DISABLE_GRAPHS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/lib64"
for d in 0 $D; do for n in 16 48; do
  $E KPROF_OUT=$O/d$d-$n.txt timeout 900 build-rig/bin/llama-bench $M -p 0 -d $d -n $n -r 1 > $O/d$d-$n.log 2>&1; echo "d=$d n=$n rc=$? $(head -1 $O/d$d-$n.txt)"
done; done
nm -C --defined-only build-rig/bin/libggml-cuda.so > $O/nm.txt
echo PROFDONE
