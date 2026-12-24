# quality of 0110 and 0113 against an independent reference: logits of the prompt path (-ub 256). Equal distance = only another rounding
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID; D=/opt/llm/tmp/kld
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_TARGET_SKETCH=0"; L1=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib; L0=/opt/llm/tmp/lib109:$L1
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -b 512 -c 2048 --chunks 4 -f $D/mix2k.txt"
timeout 900 $E LD_LIBRARY_PATH=$L0 build-rig/bin/llama-perplexity $M -ub 256 --save-all-logits /tmp/hs.kld > /tmp/hs0.log 2>&1; echo "ref (0109 lib, -ub 256) exit $?"
run() { l=$1; shift; timeout 900 $E "$@" build-rig/bin/llama-perplexity $M -ub 2 --kl-divergence-base /tmp/hs.kld --kl-divergence > /tmp/hs1.log 2>&1; echo "== $l exit $?"; grep -aE "Mean PPL|PPL\(Q\)|ln\(PPL|Mean    KLD|Maximum KLD|Median  KLD|Same top p:|ssert" /tmp/hs1.log; }
run "0109 kernels, step 256" LD_LIBRARY_PATH=$L0 KG_KV_STEP=0
run "0112, step 256" LD_LIBRARY_PATH=$L1 KG_KV_STEP=0
run "0113, step 1024" LD_LIBRARY_PATH=$L1
rm -f /tmp/hs.kld; echo QDONE
