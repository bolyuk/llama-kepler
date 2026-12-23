cd /opt/llm/llama.cpp-master; Q=/opt/llm/models/qwen4; export PATH=/opt/llm/cuda-11.8/bin:$PATH
git checkout -q ggml && git apply /tmp/bfp.diff && cmake --build build-rig --target llama-bench llama-server llama-cli llama-speculative-simple llama-perplexity -j 4 2>&1 | grep -E "error|Built target llama-server$"
python3 /opt/llm/tmp/reuse/spillgate.py build-rig/bin/libggml-cuda.so /tmp/spill-baseline.txt
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0"; M=$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
b() { $E "$@" build-rig/bin/llama-bench -m $M -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -ub 1024 -b 4096 -p 4096 -n 0 -r 3 2>/dev/null | grep pp4096 | sed 's/.*pp4096/pp4096/'; }
for i in 1 2 3; do for v in 0 1 2; do echo bfp $v; b KG_AR_BFP=$v; done; done
D=/opt/llm/tmp/kld
kld() { t=$1; base=$2; shift 2; echo "== $t $base $(date +%T)"
  $E KG_KLD_TOPK=40 KG_TARGET_SKETCH=0 "$@" build-rig/bin/llama-perplexity -m $M -ngl 99 -sm tensor -ts 50/50 -fa 1 -b 512 -c 2048 -ub 512 -f $D/mix2k.txt --chunks 6 -ot per_layer_token_embd=CPU --kl-divergence-base $D/$base.bin --kl-divergence > /tmp/q-$t.log 2>&1
  grep -aE "PPL.Q./PPL|Mean    KLD|Same top p:|abort|ssert|TV" /tmp/q-$t.log; }
for base in mix72 ref-bf16; do kld f32 $base KG_AR_BFP=0; kld int16 $base KG_AR_BFP=1; kld int8 $base KG_AR_BFP=2; kld bf16 $base KG_AR_BFP=0 GGML_CUDA_AR_BF16_THRESHOLD=1000000; done
echo QDONE
