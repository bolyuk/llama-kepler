# quality of A8 (all sites fused, router inside): distance to an independent reference (0114 kernels, prompt path -ub 256) for 0114 and A8; A8 against itself (races)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID; D=/opt/llm/tmp/kld
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_TARGET_SKETCH=0"; T=$C/targets/x86_64-linux/lib; L0=/opt/llm/tmp/lib114:$T; L1=/opt/llm/tmp/libA8b:$T
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -b 512 -c 2048 -f $D/mix2k.txt"
timeout 900 $E LD_LIBRARY_PATH=$L0 build-rig/bin/llama-perplexity $M --chunks 4 -ub 256 --save-all-logits /tmp/hs.kld > /tmp/hs0.log 2>&1; echo "ref (0114, -ub 256) exit $?"
run() { l=$1; f=$2; n=$3; shift 3; timeout 900 $E "$@" build-rig/bin/llama-perplexity $M --chunks $n -ub 2 --kl-divergence-base $f --kl-divergence > /tmp/hs1.log 2>&1; echo "== $l exit $?"; grep -aE "Mean PPL|PPL\(Q\)|ln\(PPL|Mean    KLD|Maximum KLD|Median  KLD|Same top p:|ssert" /tmp/hs1.log; }
run "0114" /tmp/hs.kld 4 LD_LIBRARY_PATH=$L0
run "A8" /tmp/hs.kld 4 LD_LIBRARY_PATH=$L1
rm -f /tmp/hs.kld
timeout 900 $E LD_LIBRARY_PATH=$L1 build-rig/bin/llama-perplexity $M --chunks 2 -ub 2 --save-all-logits /tmp/hs.kld > /tmp/hs0.log 2>&1; echo "A8 logits exit $?"
run "A8 against itself" /tmp/hs.kld 2 LD_LIBRARY_PATH=$L1
run "A8 without the router in the kernel against A8" /tmp/hs.kld 2 LD_LIBRARY_PATH=$L1 KG_SITE_ROUTER=0
run "0114 against A8" /tmp/hs.kld 2 LD_LIBRARY_PATH=$L0
rm -f /tmp/hs.kld; echo QDONE
