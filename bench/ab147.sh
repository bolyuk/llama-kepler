# English prose at 16k: how much of the distance to the exact configuration is rounding noise, how much is each part
cd /opt/llm/llama.cpp-master; D=/opt/llm/tmp/kld
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_KLD_TOPK=40 KG_TARGET_SKETCH=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib"
X="KG_AR_BFP=0 KG_QSA_PP=0 KG_QSA_INDEX=0 KG_QSA_INDEX_DEC=0 KG_TOPK_SAMPLE=0 KG_HC_POST_BATCH=0 KG_GEMM_SPLIT=0 KG_GEMM_T=0"
M="build-rig/bin/llama-perplexity -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -c 16384 --chunks 1 -f $D/wikitext-2-raw-test.txt"
B=$D/joint.kld; K="--kl-divergence-base $B --kl-divergence"
run() { t=$1; shift; echo "== $t $(date +%T)"; "$@" > /tmp/w-$t.log 2>&1; grep -aE "Mean    KLD|Same top p:|TV dist|abort\(|ssert|out of memory" /tmp/w-$t.log; }
run ref $E $X $M -b 512 -ub 512 --save-all-logits $B
run floor-gemm $E $X KG_GEMM_T=1 KG_GEMM_SPLIT=1 $M -b 512 -ub 512 $K
run floor-ub256 $E $X $M -b 512 -ub 256 $K
run kv-q8 $E $X $M -b 512 -ub 512 -ctk q8_0 -ctv q8_0 $K
run kernels-f16kv $E KG_Q8R_EXACT=0 $M -b 512 -ub 512 $K
rm -f $B; nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/; echo QDONE
