# 0110: half of the iq4_xs weights and two of four q8r bytes through I2F. Rounding of iq4_xs changes: KLD, then old and new libs in turn
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099; C=/opt/llm/cuda-11.8; D=/opt/llm/tmp/kld
git diff --quiet || { echo "tree not clean"; echo QDONE; exit 1; }
rm -rf /opt/llm/tmp/lib109; mkdir -p /opt/llm/tmp/lib109; cp -a build-rig/bin/libggml-cuda.so* /opt/llm/tmp/lib109/
git -c user.name=Claude -c user.email=claude@bolyuk.org am -q $R/0110.patch || { echo QDONE; exit 1; }
cmake --build build-rig --target llama-server llama-bench llama-perplexity llama-cli -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
python3 $R/spillgate.py /opt/llm/tmp/lib109/libggml-cuda.so --write | tail -1; python3 $R/spillgate.py build-rig/bin/libggml-cuda.so | cut -c1-150 | tail -4
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0"
L0=/opt/llm/tmp/lib109:$PWD/build-rig/bin:$C/targets/x86_64-linux/lib; L1=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
A="-b 512 -ub 2 -c 2048 --chunks 2 -f $D/mix2k.txt"
timeout 900 $B LD_LIBRARY_PATH=$L0 KG_TARGET_SKETCH=0 build-rig/bin/llama-perplexity $M $A --save-all-logits /tmp/hs.kld > /tmp/hs0.log 2>&1; echo "ref exit $?"
timeout 900 $B LD_LIBRARY_PATH=$L1 KG_TARGET_SKETCH=0 build-rig/bin/llama-perplexity $M $A --kl-divergence-base /tmp/hs.kld --kl-divergence > /tmp/hs1.log 2>&1; echo "0110 exit $?"; grep -aE "Mean    KLD|Maximum KLD|Median  KLD|Same top p:|ssert" /tmp/hs1.log; rm -f /tmp/hs.kld
for v in 0 1 1 0; do
[ $v = 0 ] && L=$L0 || L=$L1; $B LD_LIBRARY_PATH=$L build-rig/bin/llama-bench $M -p 4096 -n 0 -r 3 -b 2048 -ub 1024 2>/dev/null | grep pp | awk -F'|' -v l="pp4096 0110=$v" '{print l, $(NF-1)}'
done
for v in 0 1 1 0; do
[ $v = 0 ] && L=$L0 || L=$L1
$B LD_LIBRARY_PATH=$L build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab161-$v.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
echo "== 0110=$v $(grep -o '/[^ ]*libggml-cuda[^ ]*' /proc/$pid/maps | sort -u | head -1)"; timeout 400 python3 $R/head_test.py $U y$v | tail -7
nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | paste -sd/
grep -aE "CUDA error|out of memory|ASSERT" /tmp/ab161-$v.log | head -3; kill $pid; for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
done
echo QDONE
