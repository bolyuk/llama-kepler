# 0147: a 380k document with several questions, another chat in between, a restart; disk cache, K/V in host RAM
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; Q=/opt/llm/models/qwen4; U=http://127.0.0.1:8099; H=/opt/llm/tmp/i8r; D=/opt/llm/tmp/dcache; mkdir -p $D
export PATH=$C/bin:$PATH; cmake --build build-rig -j4 --target llama-server test-server-component 2>&1 | grep -E " error|rror:|Built target (llama-server|test-server-component)$"
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0
timeout 300 build-rig/bin/test-server-component 2>&1 | grep -E "FAILED|failures"
start() { t=$1; echo "== $t $(date +%T)"; env KG_KV_HOST=1 KG_KV_SLOT_MIB=300 build-rig/bin/llama-server -m $Q/tmp-Mix-head.gguf -a q -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -c 409600 -np 1 -ub 1024 --spec-draft-n-ubatch 256 \
    -ctkd q8_0 -ctvd q8_0 --cache-ram 512 --cache-disk $D --cache-disk-max-size 10240 --ctx-checkpoints 8 --reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 2 --host 127.0.0.1 --port 8099 > /tmp/ab272-$t.log 2>&1 & pid=$!
  for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; sleep 1; done; }
stop() { nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' '; echo "RSS $(awk '/VmRSS/ {print int($2/1024)}' /proc/$pid/status) MiB, disk $(du -sm $D | cut -f1) MiB in $(ls $D | wc -l) files, $(df -h / | awk 'NR==2 {print $4}') free"
  s=$(date +%s); kill $pid; wait $pid 2>/dev/null; echo "stopped in $(($(date +%s) - s)) s"; }
start a; python3 $H/bigswitch.py $U first; stop
start b; python3 $H/bigswitch.py $U again; stop
rm -rf $D; df -h / | tail -1; echo QDONE
