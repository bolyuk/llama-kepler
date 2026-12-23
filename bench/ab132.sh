# TOTEST checks: union of the cell lists of neighbouring queries, tokens per expert in a batch of 1024 (diagnostic build, reverted at the end)
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH; R=/opt/llm/tmp/reuse; D=/opt/llm/tmp/kld
git diff --quiet || { echo "tree not clean"; echo QDONE; exit 1; }
git apply $R/diag2.diff || { echo QDONE; exit 1; }
cmake --build build-rig --target llama-imatrix -j 4 2>&1 | grep -E " error|rror:|Built target llama-imatrix$"
cat $D/deep-ru.txt $D/ru-wikipedia.txt > /opt/llm/tmp/ru-long.txt
for t in code-py-cpp ru-long; do F=$D/$t.txt; [ -s $F ] || F=/opt/llm/tmp/$t.txt
  rm -f /opt/llm/tmp/rows.bin
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_DISABLE_GRAPHS=1 KG_XR=0 KG_DUMP_ROWS=/opt/llm/tmp/rows.bin timeout 1200 build-rig/bin/llama-imatrix \
    -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot "per_layer_token_embd=CPU,blk\.(18|19|38|39)\.ffn_(gate|up|down)_exps=CPU" -ngl 99 -fa 1 -sm layer -ts 23/18 \
    -c 16384 -b 1024 -ub 1024 --chunks 1 --no-ppl --no-op-offload -ctk q8_0 -ctv q8_0 -f $F -o /opt/llm/tmp/im.gguf > /tmp/ab132-$t.log 2>&1; echo "== $t rc=$? $(date +%T) $(stat -c %s /opt/llm/tmp/rows.bin 2>/dev/null)"
  grep -aE "ASSERT|out of memory|rror" /tmp/ab132-$t.log | grep -v fit_params | head -4
  python3 $R/exrows.py /opt/llm/tmp/rows.bin /tmp/ab132-$t.log
  nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/
done
rm -f /opt/llm/tmp/rows.bin /opt/llm/tmp/im.gguf
git apply -R $R/diag2.diff; git status --short | head -5
cmake --build build-rig --target llama-server llama-bench llama-cli llama-perplexity llama-imatrix -j 4 2>&1 | grep -E " error|Built target llama-server$"
echo QDONE
