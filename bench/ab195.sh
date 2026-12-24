# from which depth do cell lists beat the mask in the sparse attention? prompts of 1024 and 128 tokens, decode. usage of -d: prefill to that depth first
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; I=/opt/llm/tmp/i8r
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git apply $I/lists.diff || { echo QDONE; exit 1; }
cmake --build build-rig --target llama-server llama-bench llama-perplexity -j 4 2>&1 | grep -E " error|rror:|Built target llama-(server|bench|perplexity)$"; ok=${PIPESTATUS[0]}
git apply -R $I/lists.diff; [ $ok -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
A="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU -ub 1024 -b 1024 -r 3"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
b() { "$@" 2>/dev/null | grep -E "pp|tg" | awk -F'|' '{printf "%s %s;", $(NF-2), $(NF-1)}' | tr -s ' '; echo; }
for x in 4 0 4 0; do echo "limit $x"; b $E KG_QSA_LISTS_PP=$x KG_QSA_LISTS_MID=$x KG_QSA_LISTS_DEC=$x build-rig/bin/llama-bench $A -p 1024 -n 0 -d 0,1024,2048,3072,4096,6144; done
for x in 4 0; do echo "128 tokens, limit $x"; b $E KG_QSA_LISTS_PP=$x KG_QSA_LISTS_MID=$x KG_QSA_LISTS_DEC=$x build-rig/bin/llama-bench $A -p 128 -n 0 -d 1024,3072,6144; done
for x in 3 0; do echo "decode, limit $x"; b $E KG_QSA_LISTS_PP=0 KG_QSA_LISTS_DEC=$x build-rig/bin/llama-bench $A -p 0 -n 64 -d 512,1536,2560,3584,4608,5632; done
echo QDONE
