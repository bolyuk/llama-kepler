cd /opt/llm/llama.cpp-master; D=/opt/llm/tmp/reuse/gdn
for c in 2 8; do PATH=/opt/llm/cuda-11.8/bin:$PATH nvcc -DGDN_V=2 -DCPW=$c -O3 -DNDEBUG -use_fast_math -extended-lambda -std=c++17 -arch=sm_35 -w -I $D -I /opt/llm/tmp/reuse/mod -I ggml/include -I ggml/src -I ggml/src/ggml-cuda -I /opt/llm/tmp/reuse $D/cold3w.cu -L build-rig/bin -lggml-cuda -lggml-base -o $D/w$c.bin 2>&1 | grep error; done
for d in 0 1; do for c in 2 8; do echo "cols per warp $c"; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$d LD_LIBRARY_PATH=build-rig/bin:/opt/llm/cuda-11.8/lib64 timeout 300 $D/w$c.bin; done; done
. /tmp/srv85.sh
cat > $R/mem1.py <<'P'
import subprocess, sys
print("   mem", subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\\n' ' '", shell=True, capture_output=True, text=True).stdout, flush=True)
P
cat > $R/one.py <<'P'
import json, sys, urllib.request
b = {"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 8, "temperature": 0, "cache_prompt": False}
urllib.request.urlopen(urllib.request.Request(sys.argv[1] + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300).read(); print("one ok")
P
cat > $R/lt2.py <<P
import subprocess, sys
subprocess.run([sys.executable, "/opt/llm/tmp/reuse/longtest.py", "2000", sys.argv[1]])
P
cat > $R/lt12.py <<P
import subprocess, sys
subprocess.run([sys.executable, "/opt/llm/tmp/reuse/longtest.py", "12000", sys.argv[1]])
P
XARGS="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -lv 4"
srv mem 1 102400 "mem1 one mem1 head_test mem1 lt2 mem1 lt12 mem1 lt38 mem1 vary mem1" KG_GRAPH_MEM_LOG=1
grep -a "buffer size\|KV\|kv" /tmp/ab85-mem.log | head -60
grep -a "pool\|instances\|graphs" /tmp/ab85-mem.log | tail -12
echo QDONE
