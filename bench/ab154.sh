# noise floor: 268 flipped low bits in the down experts of layer 0 against the untouched file; same text and path as the joint KLD
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; D=/opt/llm/tmp/kld; Q=/opt/llm/models/qwen4; F=$Q/tmp-flip.gguf
[ $(df --output=avail -BG / | tail -1 | tr -dc 0-9) -gt 56 ] || { echo "disk"; echo QDONE; exit 1; }
cp $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf $F && python3 -I /opt/llm/tmp/moe2/flipbits.py $F blk.0.ffn_down_exps.weight 268
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_TARGET_SKETCH=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
O="-ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -b 512 -ub 2 -c 2048 --chunks 6 -f $D/mix2k.txt"
show() { echo "== $1 exit $2"; grep -aE "Mean    KLD|Maximum KLD|Median  KLD|Same top p:|ssert" /tmp/hs1.log; }
timeout 900 $E build-rig/bin/llama-perplexity -m $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf $O --save-all-logits /tmp/hs.kld > /tmp/hs0.log 2>&1; echo "ref $?"
timeout 900 $E build-rig/bin/llama-perplexity -m $F $O --kl-divergence-base /tmp/hs.kld --kl-divergence > /tmp/hs1.log 2>&1; show "268 bits in blk.0" $?
timeout 900 $E KG_XREG=0 build-rig/bin/llama-perplexity -m $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf $O --kl-divergence-base /tmp/hs.kld --kl-divergence > /tmp/hs1.log 2>&1; show "old expert kernels" $?
rm -f /tmp/hs.kld $F; df -h / | tail -1
echo QDONE
