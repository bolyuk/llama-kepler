R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
srv() { # tag nmax ctx test env...
  t=$1; n=$2; c=$3; T=$4; shift 4
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 "$@" build-rig/bin/llama-server -m $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c $c -np 1 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max $n > /tmp/ab85-$t.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "$t loaded: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
  for x in $T; do python3 $R/$x.py http://127.0.0.1:8099 $t || grep -aE "CUDA error|ASSERT|roll back|failed" /tmp/ab85-$t.log | tail; done
  echo "$t end: $(nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' ')"; grep -aE "roll back|failed to|kpool" /tmp/ab85-$t.log | sort | uniq -c | head; kill $pid; wait $pid 2>/dev/null
}
O=KG_QSA_COMPACT
srv off 1 32768 "head_test state_test" $O=0
srv on 1 32768 "head_test state_test" $O=1 KG_QSA_KPOOL_DEBUG=1
echo QDONE
