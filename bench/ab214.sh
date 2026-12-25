# where the time of the draft head goes on a 16k prompt (0126): wall time per context, kernels per context, cuBLAS shapes
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099; O=/opt/llm/tmp/prof/hd; mkdir -p $O; rm -f $O/*
g++ -O2 -shared -fPIC /opt/llm/tmp/kp/lptime.cpp -o /opt/llm/tmp/kp/lptime.so -ldl || { echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_MTP_SKETCH=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
run() { l=$1; ub=$2; n=$3; shift 3; $E "$@" build-rig/bin/llama-server $M -a q -c 32768 -ub 1024 --spec-draft-n-ubatch $ub -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > $O/$l.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== $l"; for i in $(seq 1 $n); do python3 $R/ppsrv.py $U 16000; done; kill $pid; wait $pid 2>/dev/null; grep -a LPTIME $O/$l.log; }
run wall-128 128 2 LD_PRELOAD=/opt/llm/tmp/kp/lptime.so
run wall-256 256 2 LD_PRELOAD=/opt/llm/tmp/kp/lptime.so
run wall-1024 1024 2 LD_PRELOAD=/opt/llm/tmp/kp/lptime.so
run kern-128 128 1 LD_PRELOAD=/opt/llm/tmp/kp/kprof3.so GGML_CUDA_DISABLE_GRAPHS=1 KPROF_OUT=$O/k-128.txt
run gemm-128 128 1 LD_PRELOAD=/opt/llm/tmp/kp/gemmprof.so
nm -C --defined-only build-rig/bin/libggml-cuda.so > $O/nm.txt; grep -a "GEMM" $O/gemm-128.log | grep "n -*\(  \)*128 k\|n *-*128 " | head -40; ls -la $O; echo QDONE
