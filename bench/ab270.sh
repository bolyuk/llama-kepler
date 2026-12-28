# 0145: the checkpoint in front of the last user message is kept. Old and new behaviour, with and without the thinking in the history
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; Q=/opt/llm/models/qwen4; U=http://127.0.0.1:8099; H=/opt/llm/tmp/i8r
export PATH=$C/bin:$PATH; cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E " error|rror:|Built target llama-server$"
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0
run() { t=$1; flags=$2; shift 2; echo "== $t $(date +%T)"
  env KG_KV_HOST=1 KG_KV_SLOT_MIB=300 "$@" build-rig/bin/llama-server -m $Q/tmp-Mix-head.gguf -a q -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -c 409600 -np 1 -ub 1024 --spec-draft-n-ubatch 256 \
    -ctkd q8_0 -ctvd q8_0 --cache-ram 0 $flags --spec-type draft-mtp --spec-draft-n-max 2 --host 127.0.0.1 --port 8099 > /tmp/ab270-$t.log 2>&1 & pid=$!
  for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; sleep 1; done
  python3 $H/toolloop.py $U 9000 12; echo "RSS $(awk '/VmRSS/ {print int($2/1024)}' /proc/$pid/status) MiB, available $(free -m | awk '/Mem/ {print $7}'), errors $(grep -acE 'CUDA error|ASSERT|out of memory' /tmp/ab270-$t.log)"; kill $pid; wait $pid 2>/dev/null; }
run old   "--ctx-checkpoints 4 --no-reasoning-preserve" KG_CKPT_USER=0
run old16 "--ctx-checkpoints 16 --reasoning-preserve" KG_CKPT_USER=0
run new4  "--ctx-checkpoints 4 --no-reasoning-preserve"
run new8  "--ctx-checkpoints 8 --reasoning-preserve"
echo QDONE
