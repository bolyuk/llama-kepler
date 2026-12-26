# fresh profile of 0136 for the research prompt: a round with one draft (target + head), decode at depth, a prompt (kernels + cuBLAS)
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; O=/opt/llm/tmp/prof/r136; mkdir -p $O; rm -f $O/*; R=/opt/llm/tmp/reuse
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; echo QDONE; exit; }
cmake --build build-rig -j4 --target llama-speculative-simple llama-bench 2>&1 | grep -E "rror:|Built target llama-(spec|bench)"
nm -C --defined-only build-rig/bin/libggml-cuda.so > $O/nm.txt
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
K="LD_PRELOAD=/opt/llm/tmp/kp/kprof3.so GGML_CUDA_DISABLE_GRAPHS=1"
echo "== wall time, captured graphs"; $B build-rig/bin/llama-bench $M -p 1,2 -n 0 -r 200 -b 2048 -ub 1024 2>/dev/null | grep pp | awk -F'|' '{split($(NF-1),a," "); p=$(NF-2); gsub(/[^0-9]/,"",p); printf "pp%s %s t/s = %.2f ms\n", p, a[1], p*1000/a[1]}'
for n in 64 320; do $B $K KPROF_OUT=$O/mtp-$n.txt timeout 600 build-rig/bin/llama-speculative-simple $M -c 2048 --spec-type draft-mtp --spec-draft-n-max 1 -n $n --temp 0 -p "Write a detailed explanation of how a hash table works, including collision resolution strategies and their trade-offs." > $O/mtp-$n.log 2>&1; echo "rc $?"; grep -E "decoded|n_drafted|n_accept" $O/mtp-$n.log; done
r=$(( $(grep -oE "n_drafted *= *[0-9]+" $O/mtp-320.log | grep -oE "[0-9]+$") - $(grep -oE "n_drafted *= *[0-9]+" $O/mtp-64.log | grep -oE "[0-9]+$") )); echo "rounds in the difference: $r"
python3 $R/proftop.py $O mtp:64:320 $r 26
echo "== 2 tokens at depth 81920"; for r in 3 43; do $B $K KPROF_OUT=$O/d-$r.txt timeout 900 build-rig/bin/llama-bench $M -p 2 -n 0 -d 81920 -r $r --no-warmup -b 2048 -ub 1024 2>&1 | grep pp2 | cut -c1-200; done; python3 $R/proftop.py $O d:3:43 40 12
echo "== prompt, 4096 tokens at depth 4k-8k, ms per 1024 tokens"; for p in 4096 8192; do
$B $K KPROF_OUT=$O/pp-$p.txt timeout 600 build-rig/bin/llama-bench $M -ub 1024 -b 4096 -n 0 -r 1 --no-warmup -p $p 2>&1 | grep "pp$p" | cut -c1-200
$B LD_PRELOAD=/opt/llm/tmp/kp/gemmprof.so timeout 600 build-rig/bin/llama-bench $M -ub 1024 -b 4096 -n 0 -r 1 --no-warmup -p $p > $O/gemm-$p.txt 2>&1; done
python3 $R/proftop.py $O pp:4096:8192 4 22; grep -vE "^(llama|ggml|load|\|)" $O/gemm-8192.txt | tail -30; echo ----; grep -vE "^(llama|ggml|load|\|)" $O/gemm-4096.txt | tail -30
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | paste -sd/; echo QDONE
