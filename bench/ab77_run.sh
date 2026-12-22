R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
srv() { # tag nmax env...
  t=$1; n=$2; shift 2
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 "$@" build-rig/bin/llama-server -m $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 4096 -np 1 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max $n > /tmp/ab77.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 $R/head_test.py http://127.0.0.1:8099 $t || grep -aE "CUDA error|ASSERT" /tmp/ab77.log; kill $pid; wait $pid 2>/dev/null
}
O=KG_GDN_PEND_INPLACE
srv off 1 $O=0; srv on 1 $O=1; srv onb 1 $O=1; srv offb 1 $O=0; srv n2off 2 $O=0; srv n2on 2 $O=1
echo QDONE
