# A28: up to how many tokens the dense weights stay on the column GEMV
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git apply /opt/llm/tmp/i8r/cols.diff || { echo QDONE; exit 1; }
cmake --build build-rig --target llama-bench -j 4 2>&1 | grep -E " error|rror:|Built target llama-bench$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
for c in 8 64; do echo "== KG_Q8R_COLS=$c"
$B KG_Q8R_COLS=$c build-rig/bin/llama-bench $M -p 9,10,12,14,16,20,24,28,32,40,48,64 -n 0 -r 5 -b 2048 -ub 1024 -o jsonl 2>/dev/null | python3 -c '
import sys, json
for l in sys.stdin:
    d = json.loads(l); print("pp%-4d %7.1f ms  first %.1f" % (d["n_prompt"], d["avg_ns"]/1e6, d["samples_ns"][0]/1e6))'; done
echo QDONE
