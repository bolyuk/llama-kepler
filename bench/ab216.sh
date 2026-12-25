# 0127: the draft head only stores K/V on prompt tokens; wall time of the head, then the full production test (ab215.sh)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099; O=/opt/llm/tmp/prof/hd2; mkdir -p $O; rm -f $O/*
GIT_COMMITTER_NAME=Claude GIT_COMMITTER_EMAIL=claude@bolyuk.org git am -q /opt/llm/tmp/0127-*.patch || { git am --abort; echo QDONE; exit 1; }
git log -1 --format="tree %T"
cmake --build build-rig -j4 --target llama-server llama-bench 2>&1 | grep -E " error|rror:|Built target llama-(server|bench)$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_MTP_SKETCH=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
run() { l=$1; ub=$2; shift 2; $E "$@" build-rig/bin/llama-server $M -a q -c 32768 -ub 1024 --spec-draft-n-ubatch $ub -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > $O/$l.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== $l"; python3 $R/ppsrv.py $U 16000; python3 $R/ppsrv.py $U 16000; if [ $l = plain-256 ]; then python3 $R/ppsrv.py $U 5000; python3 $R/ppsrv.py $U 5000; for n in 5000 24000; do python3 $R/longtest.py $n $U; done; fi; kill $pid; wait $pid 2>/dev/null; grep -a LPTIME $O/$l.log; }
run wall-128 128 LD_PRELOAD=/opt/llm/tmp/kp/lptime.so
run wall-256 256 LD_PRELOAD=/opt/llm/tmp/kp/lptime.so
run plain-256 256
nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd/
echo "== full production test"; bash /opt/llm/tmp/i8r/ab215.sh
