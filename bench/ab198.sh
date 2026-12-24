# new delta net kernels for prompt batches (A17): op test, speed on / off, distance to a reference with other batches, server prompts (with replay)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH; I=/opt/llm/tmp/i8r; D=/opt/llm/tmp/kld; K=/opt/llm/tmp/l8k.kld; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit 1; }
git apply $I/gdnpp.diff || { echo QDONE; exit 1; }
cmake --build build-rig --target llama-server llama-bench llama-perplexity test-backend-ops -j 4 2>&1 | grep -E " error|rror:|warning.*gated"; ok=${PIPESTATUS[0]}
git apply -R $I/gdnpp.diff; [ $ok -eq 0 ] || { echo "build failed"; echo QDONE; exit 1; }
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ngl 99 -sm tensor -ts 50/50 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU"
for n in 1 0; do $E KG_GDN_PP=$n build-rig/bin/test-backend-ops test -o GATED_DELTA_NET -b CUDA0 2>&1 | grep -aE "tests passed|FAIL|NMSE" | sort | uniq -c | head -8; done
b() { "$@" 2>/dev/null | grep -E "pp|tg" | awk -F'|' '{printf "%s %s;", $(NF-2), $(NF-1)}' | tr -s ' '; echo; }
for n in 32 0 32 0; do echo "KG_GDN_PP=$n"; b $E KG_GDN_PP=$n build-rig/bin/llama-bench $M -ub 1024 -b 2048 -r 3 -p 512,4096,8192 -n 0; done
for n in 32 0; do $E KG_MTP_SKETCH=1 KG_GDN_PP=$n build-rig/bin/llama-server $M -a q -c 32768 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab198.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "server, KG_GDN_PP=$n"; python3 $R/turns.py $U 6000 > /tmp/turns.txt; head -4 /tmp/turns.txt; timeout 600 python3 $R/longtest.py 24000 $U; grep -aE "CUDA error|ASSERT|out of memory" /tmp/ab198.log | head -3; kill $pid; wait $pid 2>/dev/null; done
P="build-rig/bin/llama-perplexity $M -b 1024 -c 8192 --chunks 2 -f $D/wikitext-2-raw-test.txt"
timeout 600 $E KG_GDN_PP=0 $P -ub 256 --save-all-logits $K > /tmp/l8k0.log 2>&1; echo "reference exit $?"
for n in 0 32; do timeout 600 $E KG_GDN_PP=$n $P -ub 512 --kl-divergence-base $K --kl-divergence > /tmp/l8k1.log 2>&1; echo "== KG_GDN_PP=$n exit $?"; grep -aE "Mean PPL\(|Mean    KLD|Median  KLD|Same top p:|ssert" /tmp/l8k1.log; done
rm -f $K; echo QDONE
