# A29, second half: the code tasks again with the fixed grader (production settings), then every task with the exact settings
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
X="KG_TARGET_SKETCH=0 KG_AR_BFP=0 KG_QSA_PP=0 KG_QSA_DEC=0 KG_QSA_INDEX=0 KG_QSA_INDEX_DEC=0 KG_TOPK_SAMPLE=0 KG_HC_POST_BATCH=0 KG_GEMM_SPLIT=0 KG_GEMM_T=0 KG_HC_SPLIT=0 KG_GDN_PP=0"
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -a q -ub 1024 --spec-draft-n-ubatch 256 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099"
start() { pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done; }
stop() { grep -aE "CUDA error|out of memory|ASSERT" $L | head -3; grep -a "eval time" $L | tail -2; nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd/; kill $pid; wait $pid 2>/dev/null; }
Q="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"
echo "== production, code again $(date +%T)"; L=/tmp/ab237a.log; $B KG_Q8R_EXACT=0 build-rig/bin/llama-server $M -c 102400 $Q > $L 2>&1 & start
python3 $R/tasks.py $U /tmp/tasks-code.json code; stop
echo "== exact, K/V f16, 40960 $(date +%T)"; L=/tmp/ab237b.log; $B $X build-rig/bin/llama-server $M -c 40960 > $L 2>&1 & start
python3 $R/tasks.py $U /tmp/tasks-exact.json code reason russian tools long32; stop
echo "== exact, K/V q8_0, 102400 $(date +%T)"; L=/tmp/ab237c.log; $B $X build-rig/bin/llama-server $M -c 102400 $Q > $L 2>&1 & start
python3 $R/tasks.py $U /tmp/tasks-exact98.json long98; stop; date +%T
echo QDONE
