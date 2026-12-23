# 0104: NaN through the int16 wire; then the full production test of HEAD (texts, 98k prompt, varied requests, memory, heat)
cd /opt/llm/tmp/kp; export PATH=/opt/llm/cuda-11.8/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID; C=/opt/llm/cuda-11.8; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
nvcc -O3 -std=c++17 -arch=sm_35 -use_fast_math -Wno-deprecated-gpu-targets nanwire.cu -o nanwire 2>&1 | grep -i " error"; ./nanwire
cd /opt/llm/llama.cpp-master; git log --oneline -1; cmake --build build-rig --target llama-server llama-bench llama-cli llama-perplexity -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
$E build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024 \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab148.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
m() { nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd/; }
python3 $R/head_test.py $U head | tail -7; timeout 900 python3 $R/longtest.py 98000 $U; m
python3 $R/vary.py $U
m; grep -aE "CUDA error|out of memory|ASSERT" /tmp/ab148.log | head -3; kill $pid; wait $pid 2>/dev/null
echo QDONE
