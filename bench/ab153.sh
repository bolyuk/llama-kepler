# KG_XREG again with the sum of x in the old order; one-token batches too
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH; R=/opt/llm/tmp/reuse; C=/opt/llm/cuda-11.8; D=/opt/llm/tmp/kld
git checkout -q -- ggml/src/ggml-cuda/kepler-gemv.cu && git apply $R/xreg.diff || { echo QDONE; exit 1; }
cmake --build build-rig --target llama-server llama-bench llama-perplexity llama-cli -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
for ub in 2 1; do A="-b 512 -ub $ub -c 2048 --chunks 2 -f $D/mix2k.txt"
timeout 900 $E KG_TARGET_SKETCH=0 KG_XREG=0 build-rig/bin/llama-perplexity $M $A --save-all-logits /tmp/hs.kld > /tmp/hs0.log 2>&1
timeout 900 $E KG_TARGET_SKETCH=0 KG_XREG=1 build-rig/bin/llama-perplexity $M $A --kl-divergence-base /tmp/hs.kld --kl-divergence > /tmp/hs1.log 2>&1; echo "ub $ub exit $?"; grep -aE "Mean    KLD|Maximum KLD|Median  KLD|Same top p:|ssert" /tmp/hs1.log; rm -f /tmp/hs.kld; done
echo QDONE
