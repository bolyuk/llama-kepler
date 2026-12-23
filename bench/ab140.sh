# 0102 final: build, spills, op tests, prefill, profile of a round at 95k
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH; R=/opt/llm/tmp/reuse; C=/opt/llm/cuda-11.8; O=/opt/llm/tmp/prof98
cmake --build build-rig --target llama-server llama-bench llama-perplexity llama-cli test-backend-ops -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
python3 $R/spillgate.py build-rig/bin/libggml-cuda.so /tmp/spill-baseline.txt | cut -c1-150 | tail -4
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
for o in TOP_K LIGHTNING_INDEXER; do echo "== $o"; $E build-rig/bin/test-backend-ops -o $o 2>&1 | grep -aE "FAIL|tests passed" | tail -4; done
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
for v in 0 1 1 0; do $E KG_TOPK_SAMPLE=$v build-rig/bin/llama-bench $M -p 4096 -n 0 -d 65536 -r 1 -b 2048 -ub 1024 2>/dev/null | grep pp | awk -F'|' -v v=$v '{print "topk_sample="v, $(NF-2), $(NF-1)}'; done
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/
sed 's/for n in 1000 95000; do$/for n in 95000; do/; s/^echo QDONE$//' /opt/llm/tmp/i8r/ab134.sh > /tmp/ab134b.sh; mv $O/d-95000.txt $O/d-95000-0101.txt; bash /tmp/ab134b.sh
echo QDONE
