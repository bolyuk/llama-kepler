# 256k, step 2c, first look: K/V in host RAM, -c 261888 -ub 512: does it fit, how fast, are questions over several passages right at 180k and 240k?
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
[ -z "$(git status --short -uno)" ] && { git apply /opt/llm/tmp/i8r/kvtier.diff || { echo QDONE; exit 1; }; }
cmake build-rig > /dev/null 2>&1; cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E " error|rror:|Built target llama-server$"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_MTP_SKETCH=1 KG_QSA_LISTS_DEC=0 KG_KV_HOST=1 KG_KV_SLOT_MIB=${SLOT:-300} LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
$E build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -a q -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -c 261888 -ub 512 --spec-draft-n-ubatch 256 \
  -ctkd q8_0 -ctvd q8_0 -np 1 --cache-ram 0 --ctx-checkpoints 4 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab251.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
grep -aE "kv_tier|n_ctx_train|out of memory|failed" /tmp/ab251.log | cut -c1-200; tail -2 /tmp/ab251.log | cut -c1-200
m() { nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' '; free -m | sed -n 2p; }
m; for p in long98 long180 long250; do echo "== $p $(date +%T)"; python3 /opt/llm/tmp/i8r/tasks.py $U /opt/llm/tmp/i8r/tasks-$p.json $p; m
grep -a "prompt eval time\|  eval time" /tmp/ab251.log | tail -24 | sed 's/.*| *\(prompt eval\|eval\) time/\1/' | sort | uniq -c | sort -k1 | head -0; grep -a "prompt eval time" /tmp/ab251.log | awk '{print $0}' | tail -12 | sort -t/ -k2 -n | tail -1 | cut -c1-200
grep -a " eval time" /tmp/ab251.log | grep -v prompt | tail -12 | grep -oE "[0-9.]+ tokens per second" | tr '\n' ' '; echo; done
grep -acE "CUDA error|ASSERT|out of memory" /tmp/ab251.log; kill $pid; wait $pid 2>/dev/null
echo QDONE
