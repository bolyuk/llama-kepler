# 0116 + 0117: rows put off up to 120 and the pause after a missed suffix draft, against the old rules (same binary)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099; I=/opt/llm/tmp/i8r
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git apply $I/both.diff || { echo QDONE; exit 1; }
cmake --build build-rig --target llama-server -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"; ok=${PIPESTATUS[0]}
git apply -R $I/both.diff
[ $ok -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
for s in new old; do e=; [ $s = old ] && e="KG_MTP_DEFER=16 KG_MTP_SAM_PAUSE=0"
$B $e build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab191-$s.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
python3 $R/samload.py $U $s $PWD
[ $s = new ] && { python3 $R/head_test.py $U new | tail -1; python3 $R/crash2.py $U; python3 $R/vary.py $U; }
nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd/
grep -aE "CUDA error|ASSERT|out of memory|cannot remove|cannot roll" /tmp/ab191-$s.log | head -3; kill $pid; wait $pid 2>/dev/null
done
echo QDONE
