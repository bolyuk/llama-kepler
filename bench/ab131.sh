# final build (0100) with the production settings: 98k prompt, images, varied requests, then the 6 usual prompts
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
cmake --build build-rig --target llama-server llama-bench llama-cli llama-perplexity -j 4 2>&1 | grep -E "error|Built target llama-server$"
env LD_LIBRARY_PATH=$PWD/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 build-rig/bin/llama-server \
  -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -a qwen4-35b-a3b -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -c 102400 -ub 1024 --spec-draft-n-ubatch 128 \
  -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024 \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab131.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
m() { echo "$1: $(nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' ')"; }
m loaded
python3 $R/head_test.py $U prod | tail -1
python3 $R/imgtest.py 1600 1200 $U | cut -c1-120; m image
python3 $R/longtest.py 98000 $U; m long
python3 $R/imgtest.py 512 384 $U | cut -c1-120
python3 $R/vary.py $U; m varied
python3 $R/head_test.py $U prod | tail -1
m end; grep -aE "CUDA error|out of memory|ASSERT|failed to" /tmp/ab131.log | grep -v fit_params | head -5
kill $pid; wait $pid 2>/dev/null
echo QDONE
