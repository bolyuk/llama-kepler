# conv state fusion for prompt batches (KG_CONV_LONG): spills, prefill A/B, bit-identity over a 8k context, kernel times, texts
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH; R=/opt/llm/tmp/reuse; D=/opt/llm/tmp/kld; C=/opt/llm/cuda-11.8; O=/opt/llm/tmp/prof103; mkdir -p $O
git diff --quiet || { echo "tree not clean"; echo QDONE; exit 1; }
git apply $R/convlong.diff || { echo QDONE; exit 1; }
cmake --build build-rig --target llama-server llama-bench llama-perplexity llama-cli -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
python3 $R/spillgate.py build-rig/bin/libggml-cuda.so /tmp/spill-baseline.txt | cut -c1-140 | tail -3
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
for v in 0 1 1 0; do $E KG_CONV_LONG=$v build-rig/bin/llama-bench $M -p 4096 -n 0 -r 3 -b 2048 -ub 1024 2>/dev/null | grep pp | awk -F'|' -v v=$v '{print "conv_long="v, $(NF-1)}'; done
A="-b 512 -ub 512 -c 8192 --chunks 1 -f $D/code-py-cpp.txt"
$E KG_CONV_LONG=0 build-rig/bin/llama-perplexity $M $A --save-all-logits /tmp/cl.kld > /tmp/cl0.log 2>&1
$E KG_CONV_LONG=1 build-rig/bin/llama-perplexity $M $A --kl-divergence-base /tmp/cl.kld --kl-divergence 2>&1 | grep -aE "Mean    KLD|Same top p:|ssert"; rm -f /tmp/cl.kld
for n in 4096 8192; do $E GGML_CUDA_DISABLE_GRAPHS=1 LD_PRELOAD=/opt/llm/tmp/kp/kprof3.so KPROF_OUT=$O/pp-$n.txt build-rig/bin/llama-bench $M -p $n -n 0 -r 1 --no-warmup -b 2048 -ub 1024 >/dev/null 2>&1; done
nm -C --defined-only build-rig/bin/libggml-cuda.so > $O/nm.txt; python3 $R/proftop.py $O pp:4096:8192 4 60 | grep -E "==|ssm|concat|cpy" | cut -c1-120
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/; echo QDONE
