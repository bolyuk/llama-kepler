# after the rebuild of the case (both cards x8 Gen3, blower on CHA_FAN4): links, memory, speed, texts, heat
cd /opt/llm/tmp/kp; export PATH=/opt/llm/cuda-11.8/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID; C=/opt/llm/cuda-11.8; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
t() { nvidia-smi --query-gpu=temperature.gpu,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader | paste -sd/; }
for f in pcie2 vramtest; do nvcc -O3 -std=c++17 -arch=sm_35 -Wno-deprecated-gpu-targets $f.cu -o $f -lpthread 2>&1 | grep -i " error"; done
echo "== pcie"; ./pcie2; t
echo "== vram"; ./vramtest; t
cd /opt/llm/llama.cpp-master; cmake --build build-rig --target llama-server llama-bench llama-cli llama-perplexity -j 4 2>&1 | grep -E " error|Built target llama-server$"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
echo "== bench"; $E build-rig/bin/llama-bench $M -p 4096 -n 128 -r 3 -b 2048 -ub 1024 2>/dev/null | grep -E "pp|tg" | awk -F'|' '{print $(NF-2), $(NF-1)}'; t
$E build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024 \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab136.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
echo "== server"; python3 $R/head_test.py $U new | tail -7
timeout 900 python3 $R/longtest.py 98000 $U; t
T0=$(date +%s); while [ $(( $(date +%s) - T0 )) -lt 480 ]; do python3 $R/head_test.py $U heat | tail -1; t; done
grep -aE "CUDA error|out of memory|ASSERT" /tmp/ab136.log | head -3; kill $pid; wait $pid 2>/dev/null
sudo -n dmesg 2>/dev/null | grep -i xid | tail -3; journalctl -k -b --no-pager 2>/dev/null | grep -i -E "xid|aer|pcieport.*error" | tail -5
echo QDONE
