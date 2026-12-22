#!/bin/bash
# kernel profile with the deferred AllReduce on (kprof3 no longer blocks): plain decode and MTP n-max 1 / 2.
# Two lengths per case; the difference drops load, prompt and warm-up. ctx0/1 = target on K40m/K40c, ctx2/3 = draft.
R=/opt/llm/tmp/reuse; O=/opt/llm/tmp/prof; mkdir -p $O; cd /opt/llm/llama.cpp-master
[ -n "$WAIT" ] && while ! grep -q "$WAIT" $R/kld.log; do sleep 5; done
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50"
E="env LD_PRELOAD=/opt/llm/tmp/kp/kprof3.so GGML_CUDA_DISABLE_GRAPHS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/lib64"
for n in 16 48; do
  $E KPROF_OUT=$O/plain-$n.txt timeout 600 build-rig/bin/llama-bench $M -p 0 -n $n -r 1 > $O/plain-$n.log 2>&1; echo "plain n=$n rc=$? $(head -1 $O/plain-$n.txt)"
done
for x in 1 2; do for n in 64 192; do
  $E KPROF_OUT=$O/mtp$x-$n.txt timeout 600 build-rig/bin/llama-speculative-simple $M -c 1024 --spec-type draft-mtp --spec-draft-n-max $x -n $n --temp 0 \
    -p "Write a detailed explanation of how a hash table works, including collision resolution strategies and their trade-offs." > $O/mtp$x-$n.log 2>&1
  echo "mtp$x n=$n rc=$? $(head -1 $O/mtp$x-$n.txt)"; grep -E "decoded|n_drafted|n_accept|accept  " $O/mtp$x-$n.log
done; done
nm -C --defined-only build-rig/bin/libggml-cuda.so > $O/nm.txt
echo PROFDONE
