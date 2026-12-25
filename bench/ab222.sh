# token split: MoE tail unfused for prompts, chunk size of the exchange
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH
git checkout -q -- . ; git apply /opt/llm/tmp/pf129.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server llama-bench llama-perplexity 2>&1 | grep -E " error|rror:|Built target llama-bench$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
$E KG_HC_SPLIT=0 build-rig/bin/llama-bench $M -p 4096 -n 0 -r 1 -b 2048 -ub 1024 >/dev/null 2>&1
b() { l=$1; shift; $E "$@" build-rig/bin/llama-bench $M -p 4096 -n 0 -r 3 -b 2048 -ub 1024 2>/tmp/ab222.err | grep "pp" | awk -F'|' -v v="$l" '{print v, $(NF-2), $(NF-1)}'; grep -aE "ASSERT|ABORT|error" /tmp/ab222.err | head -3; }
b old KG_HC_SPLIT=0; b split KG_HC_SPLIT=256; b "split, 256K chunks" GGML_CUDA_AR_COPY_CHUNK_BYTES=262144; b "split, 1M chunks" GGML_CUDA_AR_COPY_CHUNK_BYTES=1048576; b split KG_HC_SPLIT=256; b "split, 256K chunks" GGML_CUDA_AR_COPY_CHUNK_BYTES=262144; b old KG_HC_SPLIT=0
for v in 0 256; do $E KG_HC_SPLIT=$v build-rig/bin/llama-bench $M -p 256,512,8192 -n 32 -r 3 -b 2048 -ub 1024 2>/dev/null | grep -E " pp| tg" | awk -F'|' -v v=$v '{print v, $(NF-2), $(NF-1)}'; done
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/
echo QDONE
