# uneven split between the cards now that both have the same link: decode with MTP and prefill
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ctk q8_0 -ctv q8_0"
for ts in 50/50 49/51 48/52 47/53 50/50; do echo "== -ts $ts"
$E build-rig/bin/llama-bench $M -ts $ts -p 4096 -n 0 -r 2 -b 2048 -ub 1024 2>/dev/null | grep pp | awk -F'|' '{print "pp4096", $(NF-1)}'
$E build-rig/bin/llama-server $M -ts $ts -a q -c 16384 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab144.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
python3 $R/head_test.py $U ts > /tmp/ht.txt; python3 $R/head_test.py $U ts | tail -1; nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd/
grep -aE "CUDA error|out of memory|ASSERT" /tmp/ab144.log | head -3; kill $pid; wait $pid 2>/dev/null; done
echo QDONE
