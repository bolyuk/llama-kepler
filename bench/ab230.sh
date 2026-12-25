# 0131: short chat turns. Texts with both ways of copying a state, then the time of short turns old / new
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git log --oneline | head -1
cmake --build build-rig --target llama-server llama-bench -j 4 2>&1 | grep -E " error|rror:|Built target llama-(server|bench)$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
start() { $B $* build-rig/bin/llama-server $M -a q -c 40960 -ub 1024 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab230.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done; }
stop() { grep -aE "CUDA error|out of memory|ASSERT|cannot remove|cannot roll|no pinned" /tmp/ab230.log | head -3; nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd/; kill $pid; wait $pid 2>/dev/null; }
O="KG_CKPT_JOIN=0 KG_Q8R_COLS=8"
for e in "$O KG_STATE_STAGED=0" "$O" "KG_CKPT_JOIN=8"; do echo "== $e"; start $e; python3 $R/ckpt.py $U; python3 $R/turnfix.py $U 3000 | cut -d, -f1; stop; done

echo QDONE
