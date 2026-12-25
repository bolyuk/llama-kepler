# 0133-0136: single upstream commits (MoE store fix, id_slot, disk prompt cache) on top of 0132; build, op test, chat switches with and without the disk cache
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099; P=/opt/llm/tmp/pcache
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit; }
if [ "$(git log -1 --format=%s | cut -c1-17)" != "disk prompt cache" ]; then git am -q /opt/llm/tmp/i8r/013[3-6]-*.patch || { git am --abort; echo "am failed"; echo QDONE; exit; }; fi
git rev-parse HEAD^{tree}; (cmake --build build-rig -j 4 --target llama-server test-backend-ops test-server-component 2>&1 | grep -E "error|warning: unused|Built target llama-server" | head -20); date +%T
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
$B build-rig/bin/test-backend-ops test -b CUDA0 -o MUL_MAT_ID 2>&1 | tail -3; $B build-rig/bin/test-server-component 2>&1 | tail -4
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -a q -ub 1024 --spec-draft-n-ubatch 256 -np 1 --no-reasoning-preserve --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 -c 102400 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"
start() { pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done; }
stop() { grep -aE "CUDA error|out of memory|ASSERT" $L | head -3; echo "RSS MiB $(ps -o rss= -p $pid | awk '{print int($1/1024)}'), GPU $(nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader | paste -sd/)"; s=$(date +%s); kill $pid; wait $pid 2>/dev/null; echo "shutdown $(( $(date +%s) - s )) s"; }
rm -rf $P; mkdir -p $P
echo "== disk cache $(date +%T)"; L=/tmp/ab240a.log; $B KG_Q8R_EXACT=0 build-rig/bin/llama-server $M -lv 4 --cache-ram 512 --cache-disk $P --cache-disk-max-size 20480 > $L 2>&1 & start
python3 $R/diskcache.py $U /tmp/dc.json first; stop; grep -aE "prompt cache|disk|state size" $L | grep -v "task " | cut -c1-200 | tail -40; ls -la $P
echo "== after a restart $(date +%T)"; L=/tmp/ab240b.log; $B KG_Q8R_EXACT=0 build-rig/bin/llama-server $M -lv 4 --cache-ram 512 --cache-disk $P --cache-disk-max-size 20480 > $L 2>&1 & start
python3 $R/diskcache.py $U /tmp/dc.json again; stop; grep -aE "disk" $L | cut -c1-200 | tail -15; ls -la $P
rm -rf $P; date +%T; echo QDONE
