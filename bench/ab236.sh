# A29: the task benchmark on 0132, production settings against exact ones (no lm_head sketch, no wire format, K/V f16 up to 32k)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -a q -ub 1024 --spec-draft-n-ubatch 256 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099"
start() { pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done; }
stop() { grep -aE "CUDA error|out of memory|ASSERT" /tmp/ab236.log | head -3; kill $pid; wait $pid 2>/dev/null; nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/; }
echo "== production"; $B KG_Q8R_EXACT=0 build-rig/bin/llama-server $M -c 102400 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 > /tmp/ab236.log 2>&1 & start
python3 $R/tasks.py $U /tmp/tasks-prod.json; stop
echo QDONE
