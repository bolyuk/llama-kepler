# how much do the cell lists of neighbouring queries overlap in a prompt batch (diagnostic build, reverted at the end)
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH; R=/opt/llm/tmp/reuse; D=/opt/llm/tmp/kld; U=http://127.0.0.1:8099
g++ -O2 -std=c++17 $R/rowunion.cpp -o /opt/llm/tmp/i8r/rowunion
git diff --quiet || { echo "tree not clean"; echo QDONE; exit 1; }
python3 $R/rowdump.py ggml/src/ggml-cuda/kepler-qsa.cu && cmake --build build-rig --target llama-server -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
for f in code-py-cpp.txt ru-wikipedia.txt; do rm -f /opt/llm/tmp/rows.bin
env KG_DUMP_ROWS=/opt/llm/tmp/rows.bin CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 GGML_CUDA_DISABLE_GRAPHS=1 KG_XR=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib build-rig/bin/llama-server \
  -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -a q -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -c 51200 -ub 1024 -np 1 --host 127.0.0.1 --port 8099 > /tmp/ab143.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
python3 - $U $D/$f <<'P'
import sys, json, urllib.request as r
def q(p, b): return json.load(r.urlopen(r.Request(sys.argv[1] + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
t = q("/tokenize", {"content": open(sys.argv[2]).read()})["tokens"][:49152]; q("/completion", {"prompt": t, "n_predict": 1}); print(sys.argv[2], len(t), "tokens")
P
kill $pid; wait $pid 2>/dev/null; /opt/llm/tmp/i8r/rowunion /opt/llm/tmp/rows.bin; done
rm -f /opt/llm/tmp/rows.bin; git checkout -- ggml
cmake --build build-rig --target llama-server llama-bench llama-cli llama-perplexity -j 4 2>&1 | grep -E " error|Built target llama-server$"
echo QDONE
