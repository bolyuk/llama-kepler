# 0114 (wait for short catch-up decodes of the draft head): images followed by 1-6 text tokens before and after, then speed and repeated prompts
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
srv() { # <lib dir>
  $B LD_LIBRARY_PATH=$1:$C/targets/x86_64-linux/lib build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024 \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab179.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done; }
stop() { grep -aE "CUDA error|out of memory|ASSERT|cannot" /tmp/ab179.log | head -3; kill $pid; sleep 5; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null; nvidia-smi --query-gpu=temperature.gpu,memory.used,utilization.gpu --format=csv,noheader | paste -sd/; }
echo "== 0113"; srv $PWD/build-rig/bin; timeout 900 python3 $R/imgloop.py $U 2; echo "exit $?"; stop
git apply $R/0114y.diff || { echo "patch failed"; echo QDONE; exit 1; }
cmake --build build-rig --target llama-server -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
echo "== 0114"; srv $PWD/build-rig/bin; timeout 900 python3 $R/imgloop.py $U 2; echo "exit $?"; python3 $R/head_test.py $U head | tail -7; python3 $R/crash2.py $U; stop
echo QDONE
