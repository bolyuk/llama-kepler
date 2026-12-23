# indexer scores with register tiles (KG_QSA_INDEX=1 default) against the generic tile kernel (0)
cd /opt/llm/llama.cpp-master; Q=/opt/llm/models/qwen4; export PATH=/opt/llm/cuda-11.8/bin:$PATH
git checkout -q ggml common tools && git apply /tmp/qsaidx.diff && touch ggml/src/ggml-cuda/CMakeLists.txt && cmake --build build-rig --target llama-bench llama-server llama-cli llama-perplexity -j 4 2>&1 | grep -E "error|warning: .*kepler-qsa|Built target llama-server$"
python3 /opt/llm/tmp/reuse/spillgate.py build-rig/bin/libggml-cuda.so /tmp/spill-baseline.txt
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0"; M=$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
A="-ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU"
b() { $E "$@" build-rig/bin/llama-bench -m $M $A -ub 1024 -b 4096 -p 4096 -d 32768 -n 0 -r 2 2>/dev/null | grep pp4096 | sed 's/.*pp4096/pp4096/'; }
for i in 1 2; do for v in 0 1; do echo qsa_index $v; b KG_QSA_INDEX=$v; done; done
D=/opt/llm/tmp/kld; B=/tmp/deep16.kld
p() { t=$1; shift; echo "== $t $(date +%T)"; $E KG_TARGET_SKETCH=0 "$@" > /tmp/q-$t.log 2>&1; grep -aE "PPL.Q./PPL|Mean    KLD|Same top p:|ssert|CUDA error|Final" /tmp/q-$t.log; }
C="build-rig/bin/llama-perplexity -m $M $A -b 1024 -ub 512 -c 16384 --chunks 1 -f $D/code-py-cpp.txt --kl-divergence-base $B"
p base KG_QSA_INDEX=0 $C
ls -la $B
p noise KG_QSA_INDEX=0 KG_AR_BFP=0 $C --kl-divergence
p qsaidx KG_QSA_INDEX=1 $C --kl-divergence
rm -f $B
echo QDONE
