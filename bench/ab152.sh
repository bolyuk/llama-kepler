# expert kernels with x in registers (KG_XREG): build, spills, KLD on vs off (sum order of the GLU changes), 6 prompts off/on/on/off
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099; C=/opt/llm/cuda-11.8; D=/opt/llm/tmp/kld
git diff --quiet || { echo "tree not clean"; echo QDONE; exit 1; }
git -c user.name=Claude -c user.email=claude@bolyuk.org am -q $R/0106.patch && git apply $R/xreg.diff || { echo QDONE; exit 1; }
cmake --build build-rig --target llama-server llama-bench llama-perplexity llama-cli -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
python3 $R/spillgate.py build-rig/bin/libggml-cuda.so /tmp/spill-baseline.txt | cut -c1-150 | tail -4
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
A="-b 512 -ub 2 -c 2048 --chunks 3 -f $D/mix2k.txt"
timeout 900 $E KG_TARGET_SKETCH=0 KG_XREG=0 build-rig/bin/llama-perplexity $M $A --save-all-logits /tmp/hs.kld > /tmp/hs0.log 2>&1; echo "ref exit $?"
timeout 900 $E KG_TARGET_SKETCH=0 KG_XREG=1 build-rig/bin/llama-perplexity $M $A --kl-divergence-base /tmp/hs.kld --kl-divergence > /tmp/hs1.log 2>&1; echo "xreg exit $?"; grep -aE "Mean    KLD|Maximum KLD|Median  KLD|Same top p:|PPL ratio|ssert" /tmp/hs1.log; rm -f /tmp/hs.kld
for v in 0 1 1 0; do
$E KG_XREG=$v build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab152-$v.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
echo "== xreg=$v"; timeout 400 python3 $R/head_test.py $U x$v | tail -7
nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | paste -sd/
grep -aE "CUDA error|out of memory|ASSERT" /tmp/ab152-$v.log | head -3; kill $pid; for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
done
echo QDONE
