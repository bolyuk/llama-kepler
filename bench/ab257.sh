# 256k, step 2c again after the crash of ab254: is the copy of the next layer ahead worth it at 180k? then questions, rollbacks, repeated prompts, aborted prompts, images at -c 261888 -ub 1024
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
git checkout -q -- .; rm -f ggml/src/ggml-cuda/kepler-kvtier.cu ggml/src/ggml-cuda/kepler-kvtier.cuh
git apply /opt/llm/tmp/i8r/kvtier3.diff || { echo QDONE; exit 1; }
cmake build-rig > /dev/null 2>&1; cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E " error|rror:|Built target llama-server$"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_MTP_SKETCH=1 KG_KV_HOST=1 KG_KV_SLOT_MIB=${SLOT:-300} LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -a q -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099"
up() { t=$1; shift; echo "== $t $(date +%T)"; "$@" > /tmp/ab257-$t.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done; m; }
down() { m; echo "errors $(grep -acE "CUDA error|ASSERT|out of memory|cannot remove|cannot roll" /tmp/ab257-$t.log)"; kill $pid; wait $pid 2>/dev/null; }
m() { nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' '; free -m | sed -n 2p; }
S="build-rig/bin/llama-server $M -c 261888 -ub 1024 --spec-draft-n-ubatch 256 --cache-ram 0 --ctx-checkpoints 4 --mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024"
for a in 0 1; do up ahead$a $E KG_KV_AHEAD=$a $S; timeout 1900 python3 $R/kvstep.py $U 180000 1000
grep -a "prompt processing, n_tokens" /tmp/ab257-ahead$a.log | awk 'NR%24==0' | grep -oE "n_tokens = +[0-9]+|t = +[0-9.]+ s" | paste - - ; [ $a = 0 ] && down; done
python3 $R/grouptest.py $U big
for p in long180 long250; do echo "== $p $(date +%T)"; python3 /opt/llm/tmp/i8r/tasks.py $U /opt/llm/tmp/i8r/tasks-ub1024-$p.json $p | tail -2; m
grep -a "prompt eval time" /tmp/ab257-ahead1.log | awk '{for(i=1;i<=NF;i++) if($i=="/"&&$(i+1)>100000) l=$0} END {print l}' | cut -c50-200
grep -a " eval time" /tmp/ab257-ahead1.log | grep -v prompt | tail -12 | grep -oE "[0-9.]+ tokens per second" | cut -d' ' -f1 | tr '\n' ' '; echo; done
for t in ckpt cancel vary; do echo "== $t $(date +%T)"; timeout 1800 python3 $R/$t.py $U 2>&1 | tail -12 | cut -c1-200; done
echo "== crash2"; timeout 1800 python3 $R/crash2.py $U 2>&1 | grep -c ' t/s '; echo "== images"; timeout 1800 python3 $R/imgloop.py $U 1 2>&1 | tail -2 | cut -c1-200; down
echo QDONE
