# hc_post of prompt batches without divisions (KG_HC_POST_BATCH): prefill speed, KLD on code / prose / Russian, then the profile at 95k
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH; R=/opt/llm/tmp/reuse; D=/opt/llm/tmp/kld
git diff --quiet || { echo "tree not clean"; echo QDONE; exit 1; }
git apply $R/hcpost.diff || { echo QDONE; exit 1; }
cmake --build build-rig --target llama-server llama-bench llama-perplexity -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
python3 $R/spillgate.py build-rig/bin/libggml-cuda.so /tmp/spill-baseline.txt | tail -3
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
for v in 0 1 1 0; do $E KG_HC_POST_BATCH=$v build-rig/bin/llama-bench $M -p 4096 -n 0 -r 2 -b 2048 -ub 1024 2>/dev/null | grep "pp" | sed "s/^/batch=$v /" | cut -c1-20,90-; done
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/
A="-b 1024 -ub 512 -c 8192 --chunks 1 -f $D/code-py-cpp.txt"
$E KG_HC_POST_BATCH=0 build-rig/bin/llama-perplexity $M $A --save-all-logits /tmp/hcp.kld > /dev/null 2>&1
$E KG_HC_POST_BATCH=1 build-rig/bin/llama-perplexity $M $A --kl-divergence-base /tmp/hcp.kld --kl-divergence 2>&1 | grep -aE "Mean    KLD|Same top p:"
rm -f /tmp/hcp.kld
bash /opt/llm/tmp/i8r/ab134.sh
