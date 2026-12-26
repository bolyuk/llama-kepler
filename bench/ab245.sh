# Two drafts (A34): round logs of the heads v3 and A1 for the choice of the switch (bench/draftlog.diff, draftlog.py, draftsim.py)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; U=http://127.0.0.1:8099
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git apply /opt/llm/tmp/i8r/draftlog.diff && cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E " error|rror:|Built target llama-server$"
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib
T=tmp-Mix-head.gguf
for h in v3 A1; do rm -f $Q/$T
  [ $h = A1 ] && D=/opt/llm/tmp/pilotA1/mtp-A1.gguf || D=$Q/mtp-Qwen4-35B-A3B-chaintuned-v3-Q8_0.gguf
  $R/mtp-graft $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf $D $Q/$T 2>&1 | tail -1
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_MTP_ADAPT=0 build-rig/bin/llama-server -m $Q/$T -a q -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 8192 -np 1 \
    -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max 2 > /tmp/ab245-$h.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 /opt/llm/tmp/i8r/draftlog.py $U /tmp/ab245-$h.log /opt/llm/tmp/rounds-$h.txt | tail -50; kill $pid; wait $pid 2>/dev/null
done; rm -f $Q/$T
git checkout -q -- .; cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E "rror:|Built target llama-server$"; date +%T; echo QDONE
