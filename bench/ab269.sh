# How much would a faster K40m alone give? Each card in turn at a lower application clock (no VBIOS change), the base repeated.
# Runs as root for nvidia-smi -ac, the benchmarks as the normal user
[ "$1" = one ] || { trap 'nvidia-smi -i 0 -ac 3004,875; nvidia-smi -i 1 -ac 3004,875; pkill -u "$BENCH_USER" llama-server' EXIT
  for c in 875:875 810:875 745:875 875:875 875:810 875:745 810:810 745:745 875:875; do a=${c%:*}; b=${c#*:}
    nvidia-smi -i 0 -ac 3004,$a > /dev/null || exit 1; nvidia-smi -i 1 -ac 3004,$b > /dev/null || exit 1
    runuser -u "$BENCH_USER" -- bash $0 one $a $b; done; echo QDONE; exit; }
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; Q=/opt/llm/models/qwen4; U=http://127.0.0.1:8099; R=/opt/llm/tmp/reuse
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0
M="-m $Q/tmp-Mix-head.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0"
pp=$(build-rig/bin/llama-bench $M -p 4096 -n 128 -r 2 -b 2048 -ub 1024 2>/dev/null | awk -F'|' '/pp4096|tg128/ {split($(NF-1),x," "); printf "%s ", x[1]}')
build-rig/bin/llama-server $M -a q -c 32768 -np 1 -ub 1024 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 2 --host 127.0.0.1 --port 8099 > /tmp/ab269.log 2>&1 & pid=$!
for i in $(seq 1 300); do curl -sf $U/health >/dev/null && break; sleep 1; done
s=$(for k in 1 2; do python3 $R/head_test.py $U head | grep TOTAL | grep -oE '[0-9.]+ t/s'; done | tr '\n' ' ')
k=$(nvidia-smi --query-gpu=clocks.sm,temperature.gpu --format=csv,noheader | tr '\n' ' ')
kill $pid; wait $pid 2>/dev/null; echo "K40m $2 K40c $3 | pp4096, tg128: $pp| server: $s| $k $(date +%T)"
