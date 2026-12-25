# Phase 2, step 2a: how old are the cells that the sparse attention selects at 80k-100k, and how many of the old ones were not used shortly before (bench/qage.diff)
# per layer (attention layers of the target): cells per call | older than 16/32/48/64/72k: all / not used by the call before / in the last 8 / 64 calls
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
rm -rf /opt/llm/tmp/sv127 /opt/llm/tmp/sv129 /opt/llm/tmp/sv136; cp -a build-rig/bin /opt/llm/tmp/sv136
git apply /opt/llm/tmp/qage.diff && cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E " error|rror:|Built target llama-server$"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_MTP_SKETCH=1 GGML_CUDA_DISABLE_GRAPHS=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
for t in code chat; do echo "== $t $(date +%T)"
$E build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab241-$t.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
if [ $t = code ]; then python3 $R/kvstep.py $U 96000 1500; else python3 $R/tasks.py $U /tmp/qage.json long98; fi
kill $pid; wait $pid 2>/dev/null; for k in prompt decode; do grep -a "QAGE $k" /tmp/ab241-$t.log | tail -13 | sort -u -k3,3; done; done
git checkout -q -- .; cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E "rror:|Built target llama-server$"; date +%T; echo QDONE
