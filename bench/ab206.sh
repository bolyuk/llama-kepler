# sparse attention of decode batches with the kernel of kepler-qsa.cu (KG_QSA_DEC) and the depth from which lists pay
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
git apply /opt/llm/tmp/pf123.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server llama-bench llama-perplexity test-backend-ops 2>&1 | grep -E " error|rror:|Built target llama-bench$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU"
b() { $E "$@" build-rig/bin/llama-bench $M -p 2 -n 96 -d $D -r 3 -b 2048 -ub 1024 2>/dev/null | grep -E "pp|tg" | awk -F'|' '{printf "%s %s;", $(NF-2), $(NF-1)} END{print ""}' | tr -s ' '; }
for D in 8000 16000; do for v in 0 16 16 0; do echo -n "KG_QSA_DEC=$v "; b KG_QSA_DEC=$v; done; done
for D in 2700 3700 4700 5700; do for v in 9 1; do echo -n "limit $v "; b KG_QSA_LISTS_DEC=$v; done; done
echo QDONE
