# how many cells of the sparse attention have a weight that matters: real text, prompt at 4k-24k and decode after it
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
rm -rf /opt/llm/tmp/sv127 /opt/llm/tmp/sv129; cp -a build-rig/bin /opt/llm/tmp/sv129
git apply /opt/llm/tmp/qcnt.diff && cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E " error|rror:|Built target llama-server$"
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 KG_MTP_SKETCH=1 GGML_CUDA_DISABLE_GRAPHS=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
$E build-rig/bin/llama-server $M -a q -c 40960 -ub 1024 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab224.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
python3 $R/kvstep.py $U 24000 600; python3 $R/longtest.py 24000 $U; echo "below 1e-8 1e-7 1e-6 1e-5 1e-4 1e-3 of the maximum"; grep -a QCNT /tmp/ab224.log | grep prompt | awk 'NR%6<2' | head -16; grep -a QCNT /tmp/ab224.log | grep decode | tail -8
kill $pid; wait $pid 2>/dev/null; git checkout -q -- .; echo QDONE
