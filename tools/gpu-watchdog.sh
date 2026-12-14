#!/bin/bash
# Logs K40 temp/power/clocks every 2s; kills llama.cpp test processes if temp >= LIMIT.
LIMIT=${LIMIT:-82}
LOG=${LOG:-/opt/llm/gpu-watchdog.log}
while true; do
  line=$(nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,pstate,clocks_throttle_reasons.active --format=csv,noheader)
  echo "$line" >> "$LOG"
  t=$(echo "$line" | cut -d, -f2 | tr -d ' ')
  if [ "${t:-0}" -ge "$LIMIT" ]; then
    echo "$(date -Is) TEMP $t >= $LIMIT -> killing tests" >> "$LOG"
    pkill -f "llama-bench|test-backend-ops|llama-perplexity|llama-cli|llama-server|/opt/llm/kepler-bench/"
  fi
  sleep 2
done
