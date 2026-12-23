# catch-up of the draft head after suffix drafts: one wide batch (0) or fours (1)
cd /opt/llm/llama.cpp-master; R=/opt/llm/tmp/reuse; export PATH=/opt/llm/cuda-11.8/bin:$PATH; git checkout -q common tools && git apply /tmp/catchup.diff && cmake --build build-rig --target llama-server llama-bench llama-cli -j 4 2>&1 | grep -E "error|Built target llama-server$"; Q=/opt/llm/models/qwen4
go() { # tag bin-dir ctx script env...
  t=$1; b=$2; c=$3; s=$4; shift 4
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$b:/opt/llm/cuda-11.8/targets/x86_64-linux/lib "$@" $b/llama-server \
    -m $Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c $c -np 1 -ub 1024 --spec-draft-n-ubatch 128 \
    -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max 1 > /tmp/ab124-$t.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 $R/$s http://127.0.0.1:8099 $t $F || tail -5 /tmp/ab124-$t.log
  kill $pid; wait $pid 2>/dev/null
}
F="$PWD/ggml/src/ggml.c"
for i in 1 2; do go split0 $PWD/build-rig/bin 8192 edittest.py KG_MTP_CATCHUP_SPLIT=0; go split1 $PWD/build-rig/bin 8192 edittest.py; done
echo QDONE
