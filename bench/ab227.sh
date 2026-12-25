# A28: what a short chat turn costs beside its tokens (timeline of all library calls), 0130
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export CUDA_DEVICE_ORDER=PCI_BUS_ID; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
g++ -std=c++17 -O2 -shared -fPIC -I include -I ggml/include -I src /opt/llm/tmp/i8r/turntrace.cpp -o /opt/llm/tmp/i8r/turntrace.so -ldl || { echo "tracer does not build"; echo QDONE; exit 1; }
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
for s in 0 1; do
$B LD_PRELOAD=/opt/llm/tmp/i8r/turntrace.so TT_OUT=/tmp/turntrace$s.txt TT_SYNC=$s build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab227_$s.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
echo "== sync $s"; python3 $R/turnfix.py $U 3000; wc -l /tmp/turntrace$s.txt; kill $pid; wait $pid 2>/dev/null; done
echo QDONE
