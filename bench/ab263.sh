# Full tests: 0141 with up to two drafts and with one (100k), then 0142 with 256k and K/V in host RAM. Head A1 in all of them. Afterwards 36 questions at 240k
cd /opt/llm/llama.cpp-master; F=/opt/llm/tmp/reuse/fulltest.sh; export MODEL=/opt/llm/models/qwen4/tmp-Mix-head.gguf
echo "== 0141, two drafts $(date +%T)"; NMAX=2 bash $F | grep -v QDONE; cp /tmp/fulltest.log /tmp/ab263-n2.log
echo "== 0141, one draft $(date +%T)";  NMAX=1 bash $F | grep -v QDONE; cp /tmp/fulltest.log /tmp/ab263-n1.log
git am -q /opt/llm/tmp/i8r/0142-*.patch || { git am --abort; echo "0142 does not apply"; echo QDONE; exit 1; }
git rev-parse HEAD^{tree}; cmake build-rig > /dev/null 2>&1
echo "== 0142, 256k, one draft $(date +%T)"; BIG=1 NMAX=1 bash $F | grep -v QDONE; cp /tmp/fulltest.log /tmp/ab263-big.log
C=/opt/llm/cuda-11.8; U=http://127.0.0.1:8099
env LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_KV_HOST=1 KG_KV_SLOT_MIB=300 build-rig/bin/llama-server -m $MODEL -a q \
  -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 261888 -np 1 -ub 1024 --spec-draft-n-ubatch 256 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --cache-ram 0 --ctx-checkpoints 4 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max 1 > /tmp/ab263-q.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
for p in long250 more250; do echo "== $p $(date +%T)"; python3 /opt/llm/tmp/i8r/tasks.py $U /opt/llm/tmp/i8r/tasks-0142-$p.json $p | tail -2; done
grep -acE "CUDA error|ASSERT|out of memory" /tmp/ab263-q.log; kill $pid; wait $pid 2>/dev/null; date +%T; echo QDONE
