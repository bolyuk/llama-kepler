# joint KLD of the full production configuration against the exact one (F16 K/V, F32 wire, generic kernels, no sketch): decode and prompt paths
cd /opt/llm/llama.cpp-master; D=/opt/llm/tmp/kld; R=/opt/llm/tmp/reuse
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_KLD_TOPK=40 LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib"
X="KG_TARGET_SKETCH=0 KG_AR_BFP=0 KG_QSA_PP=0 KG_QSA_INDEX=0 KG_QSA_INDEX_DEC=0 KG_TOPK_SAMPLE=0 KG_HC_POST_BATCH=0 KG_GEMM_SPLIT=0 KG_GEMM_T=0"
M="build-rig/bin/llama-perplexity -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50"
B=$D/joint.kld
run() { t=$1; shift; echo "== $t $(date +%T)"; "$@" > /tmp/j-$t.log 2>&1; grep -aE "Mean PPL|Mean    KLD|Same top p:|TV dist|abort\(|ssert|out of memory" /tmp/j-$t.log; }
A="-b 512 -c 2048 -ub 1 -f $D/mix2k.txt --chunks 6"
run dec-ref $E $X $M $A --save-all-logits $B
run dec-prod $E KG_Q8R_EXACT=0 $M $A -ctk q8_0 -ctv q8_0 --kl-divergence-base $B --kl-divergence
run dec-prod-nosketch $E KG_Q8R_EXACT=0 KG_TARGET_SKETCH=0 $M $A -ctk q8_0 -ctv q8_0 --kl-divergence-base $B --kl-divergence
for f in code-py-cpp wikitext-2-raw-test ru-wikipedia; do A="-b 512 -ub 512 -c 16384 --chunks 1 -f $D/$f.txt"
run $f-ref $E $X $M $A --save-all-logits $B
run $f-prod $E KG_Q8R_EXACT=0 $M $A -ctk q8_0 -ctv q8_0 --kl-divergence-base $B --kl-divergence; done
rm -f $B; nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/; echo QDONE
