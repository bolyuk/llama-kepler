# A34: the new rule for the second draft (0137: limits 0.70 / 0.60, cut 0.40) with the heads v3 and A1 against the stock head with one draft
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; R=/opt/llm/tmp/reuse; Q=/opt/llm/models/qwen4; U=http://127.0.0.1:8099
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git apply /opt/llm/tmp/i8r/adapt2.diff && cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E " error|rror:|Built target llama-server$"
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib
MIX=Qwen4-35B-A3B-abliterated-Mix-33G.gguf; T=tmp-Mix-head.gguf
srv() { t=$1; m=$2; n=$3; shift 3; echo "== $t"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 "$@" build-rig/bin/llama-server -m $Q/$m -a q -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 8192 -np 1 \
    -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max $n > /tmp/ab248-$t.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 /opt/llm/tmp/i8r/draftlog.py $U /tmp/ab248-$t.log /dev/null; python3 $R/grouptest.py $U $t; kill $pid; wait $pid 2>/dev/null; }
srv stock-1 $MIX 1
for h in v3 A1; do rm -f $Q/$T
  [ $h = A1 ] && D=/opt/llm/tmp/pilotA1/mtp-A1.gguf || D=$Q/mtp-Qwen4-35B-A3B-chaintuned-v3-Q8_0.gguf
  $R/mtp-graft $Q/$MIX $D $Q/$T 2>&1 | tail -1
  srv $h-2 $T 2; [ $h = v3 ] && srv $h-2-nocut $T 2 KG_MTP_ADAPT_CUT=0
done; rm -f $Q/$T
srv stock-2 $MIX 2
git checkout -q -- .; cmake --build build-rig -j4 --target llama-server 2>&1 | grep -E "rror:|Built target llama-server$"; date +%T; echo QDONE
