# the last block of the target only stores its caches where the draft head reads nothing (middle of a long prompt); against 0127 (lib127)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099; D=/opt/llm/tmp/sv127
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
rm -rf $D; cp -a build-rig/bin $D
git apply /opt/llm/tmp/pf128.diff || { echo QDONE; exit 1; }
cmake --build build-rig -j4 --target llama-server llama-bench 2>&1 | grep -E " error|rror:|Built target llama-(server|bench)$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; git checkout -q -- .; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_MTP_SKETCH=1"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
for v in old new new old; do [ $v = old ] && B=$D || B=$PWD/build-rig/bin; $E LD_LIBRARY_PATH=$B:$C/targets/x86_64-linux/lib $B/llama-bench $M -p 8192 -n 0 -r 3 -b 2048 -ub 1024 2>/dev/null | grep "pp" | awk -F'|' -v v=$v '{print v, $(NF-2), $(NF-1)}'; done
run() { l=$1; B=$2; shift 2; $E LD_LIBRARY_PATH=$B:$C/targets/x86_64-linux/lib "$@" $B/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab217-$l.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "== $l"; python3 $R/ppsrv.py $U 32000; python3 $R/ppsrv.py $U 32000; python3 $R/ppsrv.py $U 32000; for n in 5000 24000 50000; do python3 $R/longtest.py $n $U; done
  nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | paste -sd/; grep -aE "CUDA error|ASSERT|out of memory" /tmp/ab217-$l.log | head -3; kill $(pgrep -x llama-server); wait $pid 2>/dev/null; }
run old $D
run new $PWD/build-rig/bin
echo QDONE
