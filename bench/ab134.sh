# where the time of a round goes at 95k tokens of context against a short one (production settings, kprof3 only during generation)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; O=/opt/llm/tmp/prof98; mkdir -p $O; U=http://127.0.0.1:8099; K=/opt/llm/tmp/kp
(cd $K; [ -s kgate.o ] || { cp /opt/llm/tmp/reuse/kgate.cu .; nvcc -c -fPIC kgate.cu -o kgate.o; }; g++ -O2 -fPIC -shared -I$C/targets/x86_64-linux/include kprof3t.cpp kgate.o -L$C/targets/x86_64-linux/lib -lcudart -ldl -o kprof3t.so) || { echo QDONE; exit 1; }
for n in 1000 95000; do
  rm -f /tmp/kprof.on
  env LD_PRELOAD=$K/kprof3t.so KPROF_TRIG=/tmp/kprof.on KPROF_OUT=$O/d-$n.txt GGML_CUDA_DISABLE_GRAPHS=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 build-rig/bin/llama-server \
    -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -a q -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -c 102400 -ub 1024 --spec-draft-n-ubatch 128 \
    -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -np 1 --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab134-$n.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  timeout 1500 python3 $R/depthprof.py $U $n /tmp/kprof.on 150; nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd/
  kill $pid; wait $pid 2>/dev/null; head -1 $O/d-$n.txt; echo "KPROF total 0 ms, 0 launches" > $O/d-0.txt
done
nm -C --defined-only build-rig/bin/libggml-cuda.so > $O/nm.txt
for n in 1000 95000; do awk -v n=$n '/ctx=0 /{s+=$3} END {print n, "target launches K40m", s}' $O/d-$n.txt; done
echo QDONE
