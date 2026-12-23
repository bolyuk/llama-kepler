cd /opt/llm/llama.cpp-master; . /tmp/srv85.sh
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/lib64"
Q8="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"; MM="--mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024"
XARGS="$Q8 -ub 1024 --spec-draft-n-ubatch 128"
srv O2 1 49152 "lp_deep lt38"
git -c user.name=Claude -c user.email=claude@bolyuk.org am -q /tmp/0090.patch && git log --oneline -1
PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-bench llama-server llama-cli llama-speculative-simple llama-perplexity -j 4 2>&1 | grep -E "error|Built target llama-server$"
for u in 512 1024; do $E build-rig/bin/llama-bench $M -p 512,4096 -n 0 -r 3 -b 2048 -ub $u 2>/dev/null | grep pp | sed 's/.*CPU |//'; done
srv N2 1 49152 "lp_deep lt38"
echo "== O2 N2"; python3 $R/lp_cmp.py O2 N2
echo QDONE
