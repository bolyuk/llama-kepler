cd /opt/llm/llama.cpp-master; Q=/opt/llm/models/qwen4
b() { env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 "$@" build-rig/bin/llama-bench -m $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -ub 1024 -b 4096 -p 4096 -n 0 -r 3 2>/dev/null | grep pp4096; }
for i in 1 2; do echo f32; b A=1; echo bf16-large; b GGML_CUDA_AR_BF16_THRESHOLD=1000000; done
echo QDONE
