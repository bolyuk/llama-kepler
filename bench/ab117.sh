# per kind of text: stock head with 1 draft against v3 with 2 drafts (gate = the second draft only when p of the first is above it)
R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
srvm() { # tag model nmax env...
  t=$1; m=$2; n=$3; shift 3
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 "$@" build-rig/bin/llama-server -m $Q/$m -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 8192 -np 1 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max $n > /tmp/ab117-$t.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 $R/grouptest.py http://127.0.0.1:8099 $t || tail -5 /tmp/ab117-$t.log
  nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' '; echo; kill $pid; wait $pid 2>/dev/null
}
srvm stock-1 Mix-q4k.gguf 1
srvm v3-2 Mix-q4k-mtp-v3.gguf 2
srvm v3-2-gate0.6 Mix-q4k-mtp-v3.gguf 2 KG_MTP_P_NEXT=0.6
srvm v3-2-gate0.9 Mix-q4k-mtp-v3.gguf 2 KG_MTP_P_NEXT=0.9
srvm v3-1 Mix-q4k-mtp-v3.gguf 1
srvm stock-1b Mix-q4k.gguf 1
echo QDONE
