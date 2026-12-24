# cell lists from 4096 cells on (prompts) and 6144 (decode): speed of whole prompts, distance to an independent reference (mask, -ub 512) at positions 4096-8191
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; I=/opt/llm/tmp/i8r; D=/opt/llm/tmp/kld; K=/opt/llm/tmp/l8k.kld
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git apply $I/lists.diff || { echo QDONE; exit 1; }
cmake --build build-rig --target llama-server llama-bench llama-perplexity -j 4 2>&1 | grep -E " error|rror:"; ok=${PIPESTATUS[0]}
git apply -R $I/lists.diff; [ $ok -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"; OLD="KG_QSA_LISTS_PP=4 KG_QSA_LISTS_DEC=3"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU"
b() { "$@" 2>/dev/null | grep -E "pp|tg" | awk -F'|' '{printf "%s %s;", $(NF-2), $(NF-1)}' | tr -s ' '; echo; }
for l in new old new old; do x=; [ $l = old ] && x=$OLD; echo "$l"; b $E $x build-rig/bin/llama-bench $M -ub 1024 -b 2048 -r 3 -p 4096,8192 -n 0; done
for t in code-py-cpp wikitext-2-raw-test; do
  P="build-rig/bin/llama-perplexity $M -b 1024 -c 8192 --chunks 2 -f $D/$t.txt"
  timeout 600 $E $OLD $P -ub 512 --save-all-logits $K > /tmp/l8k0.log 2>&1; echo "$t reference exit $?"
  for l in old new; do x=; [ $l = old ] && x=$OLD; timeout 600 $E $x $P -ub 1024 --kl-divergence-base $K --kl-divergence > /tmp/l8k1.log 2>&1; echo "== $l exit $?"; grep -aE "Mean PPL|PPL\(Q\)|Mean    KLD|Median  KLD|Same top p:|ssert" /tmp/l8k1.log; done
  rm -f $K
done
echo QDONE
