# heat with the quieter fan curve (100 % at 80 C instead of 65 C): long prompt + 10 min of load, stops when a card reaches 78 C
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; R=/opt/llm/tmp/reuse; U=http://127.0.0.1:8099
H=$(grep -l '^nct6776$' /sys/class/hwmon/hwmon*/name | head -1 | xargs dirname)
E="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
$E build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -a q -c 102400 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --no-reasoning-preserve \
  --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/ab137.log 2>&1 &
pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
( while kill -0 $pid 2>/dev/null; do
    a=($(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)); k=$(nvidia-smi -i 1 --query-gpu=fan.speed,clocks.sm --format=csv,noheader | tr -d ' ')
    echo "$(date +%T) K40m ${a[0]} K40c ${a[1]} own/clock $k pwm1 $(cat $H/pwm1) fan1 $(cat $H/fan1_input) fan4 $(cat $H/fan4_input) blower $(cat $H/fan5_input)"
    if [ "${a[0]:-99}" -ge 78 ] || [ "${a[1]:-99}" -ge 78 ]; then echo "STOP: 78 C reached"; kill $pid; fi
    sleep 15; done ) > /opt/llm/tmp/i8r/ab137-temps.txt & mon=$!
timeout 900 python3 $R/longtest.py 98000 $U
T0=$(date +%s); while kill -0 $pid 2>/dev/null && [ $(( $(date +%s) - T0 )) -lt 600 ]; do python3 $R/head_test.py $U quiet | tail -1; done
kill $pid 2>/dev/null; wait $pid 2>/dev/null; wait $mon
awk 'NR%4==0' /opt/llm/tmp/i8r/ab137-temps.txt | tail -20
echo "max K40m $(awk '{print $3}' /opt/llm/tmp/i8r/ab137-temps.txt | sort -n | tail -1) K40c $(awk '{print $5}' /opt/llm/tmp/i8r/ab137-temps.txt | sort -n | tail -1)"; grep STOP /opt/llm/tmp/i8r/ab137-temps.txt
echo QDONE
