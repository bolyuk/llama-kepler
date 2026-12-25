# full production test of 0130 (clean build)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
cmake --build build-rig --target llama-server llama-bench -j 4 2>&1 | grep -E " error|rror:|Built target llama-(server|bench)$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
$B build-rig/bin/llama-bench $M -p 4096 -n 0 -r 3 -b 2048 -ub 1024 2>/dev/null | grep pp | awk -F'|' '{print "pp4096", $(NF-1)}'
$B build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024 \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab226.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
m() { nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd/; }
python3 $R/head_test.py $U head | tail -7; python3 $R/crash2.py $U; m; timeout 900 python3 $R/longtest.py 98000 $U; m
python3 $R/cancel.py $U; python3 $R/vary.py $U; python3 $R/turns.py $U 3000 > /tmp/turns.txt; head -4 /tmp/turns.txt; python3 $R/edittest.py $U e src/llama-context.cpp; python3 $R/imgloop.py $U 1
m; grep -aE "CUDA error|out of memory|ASSERT|cannot remove|cannot roll" /tmp/ab226.log | head -3; kill $pid; wait $pid 2>/dev/null
for t in 16 64 128 64 16 128; do $B KG_TSK_T=$t build-rig/bin/llama-server $M -a q -c 40960 -ub 1024 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab226k.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
echo "== KG_TSK_T=$t"; python3 $R/head_test.py $U h | tail -1; python3 $R/kvstep.py $U 5000 1500; kill $pid; wait $pid 2>/dev/null; done
echo QDONE
