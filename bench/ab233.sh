# A27: kernels of a 3-token batch against a 2-token batch (target alone), and the wall time of 1-4 tokens with captured graphs
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; O=/tmp/kp233; mkdir -p $O; R=/opt/llm/tmp/reuse
nm -C build-rig/bin/libggml-cuda.so | awk '$2 ~ /^[tTwW]$/' > $O/nm.txt
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
$B build-rig/bin/llama-bench $M -p 1,2,3,4 -n 0 -r 200 -b 2048 -ub 1024 2>/dev/null | grep pp | awk -F'|' '{split($(NF-1),a," "); p=$(NF-2); gsub(/[^0-9]/,"",p); printf "pp%s %s t/s = %.2f ms\n", p, a[1], p*1000/a[1]}'
for p in 2 3; do for r in 5 65; do
$B LD_PRELOAD=/opt/llm/tmp/kp/kprof3.so GGML_CUDA_DISABLE_GRAPHS=1 KPROF_OUT=$O/pp$p-$r.txt build-rig/bin/llama-bench $M -p $p -n 0 -r $r --no-warmup -b 2048 -ub 1024 >/dev/null 2>&1; done; done
python3 $R/proftop.py $O pp2:5:65 60 pp3:5:65 60 34
echo QDONE
