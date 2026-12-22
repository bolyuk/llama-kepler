R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; cd /opt/llm/llama.cpp-master
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1"
srv() { # tag model
  $E build-rig/bin/llama-server -m $Q/$2 -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 32768 -np 1 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max 1 > /tmp/q4ks.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 $R/head_test.py http://127.0.0.1:8099 $1; nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd' '; kill $pid; wait $pid 2>/dev/null
}
B=Qwen4-35B-A3B-abliterated-Mix-33G.gguf; N=Mix-q4k.gguf
srv iq4 $B; srv q4k $N; srv q4k-b $N; srv iq4-b $B
MODEL=$Q/$N NREQ=70 bash $R/memgrow3.sh | grep -E "^start|^end|FAIL|CUDA error"
for m in $B $N $N $B; do echo "== $m"; $E build-rig/bin/llama-bench -m $Q/$m -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -p 2,3,4,512 -n 128 -r 3 2>/dev/null | grep -E "tg|pp" | awk -F'|' '{print $(NF-2), $(NF-1)}'; done
echo QDONE
