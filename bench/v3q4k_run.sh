R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
N=Mix-q4k.gguf; V=Mix-q4k-mtp-v3.gguf
[ -s $Q/$V ] || $R/mtp-graft $Q/$N $Q/mtp-Qwen4-35B-A3B-chaintuned-v3-Q8_0.gguf $Q/$V
srv() { # tag model nmax ctx env...
  t=$1; m=$2; n=$3; c=$4; shift 4
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 "$@" build-rig/bin/llama-server -m $Q/$m -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c $c -np 1 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max $n > /tmp/v3q.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 $R/head_test.py http://127.0.0.1:8099 $t || grep -a "CUDA error" /tmp/v3q.log; nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd' '
  kill $pid; wait $pid 2>/dev/null
}
srv n1 $N 1 4096 A=1; srv v3-n2-g90 $V 2 4096 KG_MTP_P_NEXT=0.9; srv v3-n2-g80 $V 2 4096 KG_MTP_P_NEXT=0.8; srv v3-n2-g95 $V 2 4096 KG_MTP_P_NEXT=0.95
srv v3-n1 $V 1 4096 A=1; srv v3-n2-g90b $V 2 4096 KG_MTP_P_NEXT=0.9; srv n1b $N 1 4096 A=1
srv v3-n2-32k $V 2 32768 KG_MTP_P_NEXT=0.9
echo QDONE
