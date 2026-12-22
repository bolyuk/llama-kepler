#!/bin/bash
# quality of one scale per G blocks of 32 weights (100000 = per row) for the dense q8_0 weights (bench/fake-i8r.diff), exact lm_head
D=/opt/llm/tmp/kld; R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-bench llama-server llama-cli llama-speculative-simple llama-perplexity -j 3 > $R/buildi8r.log 2>&1 || { grep -a error $R/buildi8r.log; echo I8RDONE; exit 1; }
# usage: i8r_kld.sh "G[:name,name..]" ...
for c in "${@:-100000}"; do g=${c%%:*}; n=; [[ $c == *:* ]] && n=KG_FAKE_I8R_ONLY=${c#*:}
  echo "== KG_FAKE_I8R=$g $n $(date +%T)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_KLD_TOPK=40 KG_TARGET_SKETCH=0 KG_FAKE_I8R=$g $n build-rig/bin/llama-perplexity -m $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -b 512 -c 2048 -ub 1 --kl-divergence-base $D/mix72.bin --kl-divergence > $R/i8r-$g.log 2>&1
  grep -aE "Mean PPL.Q|Mean    KLD|Same|TV dist|rror|abort" $R/i8r-$g.log; grep -a "KG_FAKE_I8R" $R/i8r-$g.log | tail -1
done
echo I8RDONE
