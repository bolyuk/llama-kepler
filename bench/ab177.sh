# full production test of 0110-0113: KLD of the larger n_kv step, spills, prompts, repeated prompts, texts, 98k prompt, varied requests, memory, heat
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099; D=/opt/llm/tmp/kld
git reset -q --hard 90dc449; git -c user.name=Claude -c user.email=claude@bolyuk.org am -q $R/0110.patch $R/0111.patch $R/0112.patch $R/0113.patch || { echo "patch failed"; echo QDONE; exit 1; }
git log --oneline -4; cmake --build build-rig --target llama-server llama-bench llama-perplexity llama-cli -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
python3 $R/spillgate.py build-rig/bin/libggml-cuda.so | cut -c1-170 | tail -6
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
A="-b 512 -ub 2 -c 2048 --chunks 2 -f $D/mix2k.txt"
timeout 900 $B KG_KV_STEP=0 KG_TARGET_SKETCH=0 build-rig/bin/llama-perplexity $M $A --save-all-logits /tmp/hs.kld > /tmp/hs0.log 2>&1; echo "ref exit $?"
for s in 1024 0; do timeout 900 $B KG_KV_STEP=$s KG_TARGET_SKETCH=0 build-rig/bin/llama-perplexity $M $A --kl-divergence-base /tmp/hs.kld --kl-divergence > /tmp/hs1.log 2>&1; echo "KLD step $s against 0, exit $?"; grep -aE "Mean    KLD|Maximum KLD|Median  KLD|Same top p:|ssert" /tmp/hs1.log; done; rm -f /tmp/hs.kld
$B build-rig/bin/llama-bench $M -p 4096 -n 0 -r 3 -b 2048 -ub 1024 2>/dev/null | grep pp | awk -F'|' '{print "pp4096", $(NF-1)}'
$B build-rig/bin/llama-server $M -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024 \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab177.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
m() { nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd/; }
python3 $R/head_test.py $U head | tail -7; python3 $R/crash2.py $U; m; timeout 900 python3 $R/longtest.py 98000 $U; m
python3 $R/vary.py $U
m; grep -aE "CUDA error|out of memory|ASSERT|cannot remove|cannot roll" /tmp/ab177.log | head -3; kill $pid; wait $pid 2>/dev/null
echo QDONE
