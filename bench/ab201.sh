# grouped expert GEMM: 128 rows and 256 threads per block, tiles of up to 16 columns with the weights in registers; against 0120 (lib120)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH
rm -rf /opt/llm/tmp/lib120; mkdir -p /opt/llm/tmp/lib120
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server llama-bench llama-perplexity test-backend-ops 2>&1 | grep -E " error|rror:|Built target llama-bench$"
cp -a build-rig/bin/*.so* /opt/llm/tmp/lib120/
git apply /opt/llm/tmp/pf121.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server llama-bench llama-perplexity test-backend-ops 2>&1 | grep -E " error|rror:|Built target llama-bench$"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0"
L="LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"; O="LD_LIBRARY_PATH=/opt/llm/tmp/lib120:$C/targets/x86_64-linux/lib"
G=/opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
M="-m $G -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
$E $L KG_ID_GEMV_MAX=8 build-rig/bin/test-backend-ops test -o MUL_MAT_ID 2>&1 | grep -aE "FAIL|tests passed|Backend .*: " | head
for v in old new new old; do [ $v = old ] && X="$O" || X="$L"; $E $X build-rig/bin/llama-bench $M -p 512,4096,8192 -n 0 -r 2 -b 2048 -ub 1024 2>/dev/null | grep "pp" | awk -F'|' -v v=$v '{print v, $(NF-2), $(NF-1)}'; done
echo "== limit between the GEMV per token and the grouped kernel"
for m in 256 128 64; do $E $L KG_ID_GEMV_MAX=$m build-rig/bin/llama-bench $M -p 96,128,192,256 -n 0 -r 3 -b 2048 -ub 1024 2>/dev/null | grep "pp" | awk -F'|' -v v=$m '{print v, $(NF-2), $(NF-1)}'; done
nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd/
echo QDONE
