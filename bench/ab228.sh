# A28: ms per prompt batch by its size (warm graphs in the bench), and the kernels of 10, 32, 70 and 160 tokens
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; O=/tmp/lkp28; mkdir -p $O
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
$B build-rig/bin/llama-bench $M -p 1,2,4,5,8,10,12,16,24,32,48,64,65,80,96,128,160,192,256,384 -n 0 -r 5 -b 2048 -ub 1024 -o jsonl 2>/dev/null | python3 -c '
import sys, json
for l in sys.stdin:
    d = json.loads(l); print("pp%-4d %7.1f ms  %6.1f t/s  first %.1f" % (d["n_prompt"], d["avg_ns"]/1e6, d["avg_ts"], d["samples_ns"][0]/1e6))'
$B KG_ID_GEMV_MAX=32 build-rig/bin/llama-bench $M -p 48,64 -n 0 -r 5 -b 2048 -ub 1024 2>/dev/null | grep pp | awk -F'|' '{print "id_max 32", $(NF-2), $(NF-1)}'
for p in 10 32 70 160; do
$B LD_PRELOAD=/opt/llm/tmp/kp/kprof3.so GGML_CUDA_DISABLE_GRAPHS=1 KPROF_OUT=$O/pp$p.txt build-rig/bin/llama-bench $M -p $p -n 0 -r 9 --no-warmup -b 2048 -ub 1024 2>/dev/null | grep pp | awk -F'|' '{print "profiled", $(NF-2), $(NF-1)}'
echo "== $p"; head -28 $O/pp$p.txt | cut -c1-150; done
echo QDONE
