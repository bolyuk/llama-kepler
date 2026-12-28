# does the K40c follow its application clock? a kernel bound by instructions, one card at a time
cd /opt/llm/tmp; B="/opt/llm/tmp/moe2/moearith"
export LD_LIBRARY_PATH=/opt/llm/llama.cpp-master/build-rig/bin:/opt/llm/cuda-11.8/targets/x86_64-linux/lib CUDA_DEVICE_ORDER=PCI_BUS_ID
for g in 0 1; do for c in 875 745 875; do nvidia-smi -i $g -ac 3004,$c >/dev/null; sleep 1
  (CUDA_VISIBLE_DEVICES=$g timeout 60 runuser -u "$BENCH_USER" -- env LD_LIBRARY_PATH=$LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID $B > /tmp/clk.out 2>&1) & p=$!
  s=""; for i in $(seq 1 6); do sleep 0.7; s="$s $(nvidia-smi -i $g --query-gpu=clocks.sm,utilization.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits | tr -d ' ')"; done; wait $p
  echo "card $g app $c | $s | $(tail -4 /tmp/clk.out | tr '\n' ' ' | cut -c1-420)"; done; done
nvidia-smi -i 0 -ac 3004,875; nvidia-smi -i 1 -ac 3004,875
