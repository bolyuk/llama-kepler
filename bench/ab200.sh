# n-gram rows of a prompt read ahead by a thread (KG_READ_AHEAD) vs only by the decode itself; texts the page cache has not seen
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E "error|warning: unused|Built target llama-server" | head -20
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_MTP_SKETCH=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
G=/opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
M="-m $G -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU"
S="--spec-type draft-mtp --spec-draft-n-max 1 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 128"
run() { l=$1; shift; python3 $R/ppcold.py drop $G; $E "$@" build-rig/bin/llama-server $M $S -a q -c 32768 -ub 1024 -np 1 --no-reasoning-preserve --host 127.0.0.1 --port 8099 > /tmp/ab200.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; sleep 1; done
  echo "== $l"; python3 $R/ppcold.py $U 12000 4; kill $(pgrep -x llama-server); wait $pid 2>/dev/null; grep -iE "error|abort|assert" /tmp/ab200.log | grep -v fit_params | head -3; }
run "off" KG_READ_AHEAD=0
run "2048 ahead" KG_READ_AHEAD=2048
run "8192 ahead" KG_READ_AHEAD=8192
run "off again" KG_READ_AHEAD=0
echo QDONE
