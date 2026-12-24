# where did the 10 % of the iq4_xs GLU go? kernel times in the model, 0109 against 0110; graphs per batch width
cd /opt/llm/llama.cpp-master; O=/opt/llm/tmp/prof110; mkdir -p $O; C=/opt/llm/cuda-11.8; export PATH=$C/bin:$PATH
for l in /opt/llm/tmp/lib109 build-rig/bin; do cuobjdump -elf $l/libggml-cuda.so 2>/dev/null | grep -oE "_Z6kx_gluILi0E[A-Za-z0-9_]*" | sort -u | head -1 > /tmp/n.txt; cuobjdump -sass -fun $(cat /tmp/n.txt) $l/libggml-cuda.so 2>/dev/null > /tmp/s.txt; echo "$l $(cat /tmp/n.txt) PRMT $(grep -c PRMT /tmp/s.txt) I2F $(grep -c I2F /tmp/s.txt)"; done
M="-m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0"
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0"
i=0; for L in /opt/llm/tmp/lib109 $PWD/build-rig/bin; do for p in 2 3; do
$B LD_LIBRARY_PATH=$L:$PWD/build-rig/bin:$C/targets/x86_64-linux/lib GGML_CUDA_DISABLE_GRAPHS=1 LD_PRELOAD=/opt/llm/tmp/kp/kprof3.so KPROF_OUT=$O/$i-$p.txt timeout 900 build-rig/bin/llama-bench $M -p $p -n 0 -r 20 --no-warmup 2>/dev/null | grep pp | cut -c100-260
done; i=$((i+1)); done
nm -C --defined-only build-rig/bin/libggml-cuda.so > $O/nm.txt; ls -la $O; head -5 $O/0-2.txt; cat /opt/llm/tmp/reuse/proftop.py | head -40
grep -hE "kx_glu|kx_down" $O/0-2.txt | head; echo; grep -hE "kx_glu|kx_down" $O/1-2.txt | head
echo QDONE
