#!/bin/bash
# Logs K40 temp/power/clocks every 2s; kills llama.cpp test processes if temp >= LIMIT.
# Last resort (owner asked 2026-12-14: on power/card trouble rather shut things down):
# temp >= HARD (card still heating after the kill, e.g. dead fan/airflow) or nvidia-smi failing
# 5x in a row (GPU fell off the bus / Xid) -> power off this VM.
LIMIT=${LIMIT:-82}
HARD=${HARD:-90}
LOG=${LOG:-/opt/llm/gpu-watchdog.log}
fails=0
while true; do
  if line=$(timeout 20 nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,pstate,clocks_throttle_reasons.active --format=csv,noheader) && [ -n "$line" ]; then
    fails=0
    echo "$line" >> "$LOG"
    t=$(echo "$line" | cut -d, -f2 | tr -d " ")
    if [ "${t:-0}" -ge "$LIMIT" ]; then
      echo "$(date -Is) TEMP $t >= $LIMIT -> killing tests" >> "$LOG"
      pkill -f "llama-bench|test-backend-ops|llama-perplexity|llama-cli|llama-server|/opt/llm/kepler-bench/"
    fi
    if [ "${t:-0}" -ge "$HARD" ]; then
      echo "$(date -Is) TEMP $t >= $HARD -> poweroff" >> "$LOG"; sync; systemctl poweroff
    fi
  else
    fails=$((fails+1))
    echo "$(date -Is) nvidia-smi failed ($fails)" >> "$LOG"
    if [ "$fails" -ge 5 ]; then
      pkill -f "llama-bench|test-backend-ops|llama-perplexity|llama-cli|llama-server|/opt/llm/kepler-bench/"
      echo "$(date -Is) GPU unreachable -> poweroff" >> "$LOG"; sync; systemctl poweroff
    fi
  fi
  sleep 2
done
