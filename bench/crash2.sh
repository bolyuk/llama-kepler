# crash on a repeated prompt: 1 = only the safety net in common_memory::seq_rm, 2 = whole patch
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
bld() { cmake --build build-rig --target llama-server llama-bench llama-perplexity llama-cli -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }; }
for v in 1 2; do
  git reset -q --hard 90dc449
  if [ $v = 1 ]; then git apply $R/net-only.diff || { echo "patch failed"; echo QDONE; exit 1; }
  else git -c user.name=Claude -c user.email=claude@bolyuk.org am -q $R/0110fix.patch || { echo "patch failed"; echo QDONE; exit 1; }; fi
  bld
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_MTP_DEBUG=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib \
  timeout -s KILL 400 build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -a q -c 32768 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/crash2-$v.log 2>&1 &
  pid=$!; for i in $(seq 1 200); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 $R/crash2.py $U
  echo "== variant $v alive: $(kill -0 $pid 2>/dev/null && echo yes || echo NO)"
  if [ $v = 2 ]; then timeout 120 python3 $R/head_test.py $U fix | tail -1; fi
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  grep -aE "roll back|failed to remove|clearing the seq|stale deferred|pos_max=" /tmp/crash2-$v.log | cut -c1-200 | sort | uniq -c | tail
done
echo QDONE
