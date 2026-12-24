# why is a prompt slower in the server than in llama-bench? 24k prompt, second run of the same text (n-gram rows in RAM): without the head, with it at several batch sizes, without the replay
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_MTP_SKETCH=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU"
S="--spec-type draft-mtp --spec-draft-n-max 1 -ctkd q8_0 -ctvd q8_0"
run() { l=$1; shift; $E build-rig/bin/llama-server $M -a q -c 32768 -ub 1024 -np 1 --no-reasoning-preserve "$@" --host 127.0.0.1 --port 8099 > /tmp/ab199.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== $l"; for i in 1 2 3; do python3 $R/ppsrv.py $U 16000; done; nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd/; kill $pid; wait $pid 2>/dev/null; }
run "no head"
run "no head, no checkpoints" --ctx-checkpoints 0
run "head, 128" $S --spec-draft-n-ubatch 128
run "head, 512" $S --spec-draft-n-ubatch 512
run "head, 1024" $S --spec-draft-n-ubatch 1024
$E build-rig/bin/llama-bench $M -ub 1024 -b 2048 -r 2 -p 16000 -n 0 2>/dev/null | grep pp | awk -F'|' '{print "llama-bench", $(NF-2), $(NF-1)}'
echo QDONE
