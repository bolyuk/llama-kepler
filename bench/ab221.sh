# token split of the hyper-connections, receive no longer waits for the card's own work; GEMM times per shape
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH
git checkout -q -- . ; git apply /opt/llm/tmp/pf129.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server llama-bench llama-perplexity 2>&1 | grep -E " error|rror:|Built target llama-bench$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
$E KG_HC_SPLIT=0 build-rig/bin/llama-bench $M -p 4096 -n 0 -r 1 -b 2048 -ub 1024 >/dev/null 2>&1
b() { l=$1; shift; $E "$@" build-rig/bin/llama-bench $M -p 4096 -n 0 -r 3 -b 2048 -ub 1024 2>/tmp/ab221.err | grep "pp" | awk -F'|' -v v="$l" '{print v, $(NF-2), $(NF-1)}'; grep -aE "ASSERT|ABORT|error" /tmp/ab221.err | head -3; }
b old KG_HC_SPLIT=0; b "split" KG_HC_SPLIT=256; b "split, whole sums" KG_HC_SPLIT_RS=0; b "split, FP32 halves" KG_HC_SPLIT_WIRE=0; b "split" KG_HC_SPLIT=256; b old KG_HC_SPLIT=0
for s in 0 256; do for p in 4096 8192; do $E KG_HC_SPLIT=$s LD_PRELOAD=/opt/llm/tmp/kp/kprof3.so GGML_CUDA_DISABLE_GRAPHS=1 KPROF_OUT=/tmp/kp221-$s-$p.txt build-rig/bin/llama-bench $M -p $p -n 0 -r 1 --no-warmup -b 2048 -ub 1024 >/dev/null 2>&1; done; done
nm -C build-rig/bin/libggml-cuda.so | awk '$2 ~ /^[tTwW]$/' > /tmp/nm.txt; cp /tmp/nm.txt /tmp/kp221-nm.txt
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/
echo QDONE
