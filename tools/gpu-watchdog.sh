#!/bin/bash
# Logs K40 temp/power/clocks every 2s; kills llama.cpp test processes if temp >= LIMIT.
# Last resort (owner asked 2026-12-14: on power/card trouble rather shut things down):
# temp >= HARD (card still heating after the kill, e.g. dead fan/airflow) or nvidia-smi failing
# 5x in a row (GPU fell off the bus / Xid) -> power off this host (VM 105 then; gpu-rig now: the whole box).
LIMIT=${LIMIT:-82}
HARD=${HARD:-90}
LOG=${LOG:-/opt/llm/gpu-watchdog.log}
# Matrix + ntfy via the Grafana-webhook relay on CT125 (best effort, 5 s max) -> the owner learns why the box vanished.
RELAY=${RELAY:-http://10.0.4.125:9099/}
notify() {  # $1 severity, $2 summary
  curl -s -m 5 -o /dev/null -H 'Content-Type: application/json' -X POST "$RELAY" -d "{\"status\":\"firing\",\"alerts\":[{\"labels\":{\"alertname\":\"GPU rig watchdog\",\"severity\":\"$1\",\"area\":\"gpu\"},\"annotations\":{\"summary\":\"$2\"}}]}" || true
}
fails=0
last_kill_note=0
while true; do
  if line=$(timeout 20 nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,pstate,clocks_throttle_reasons.active --format=csv,noheader) && [ -n "$line" ]; then
    fails=0
    echo "$line" >> "$LOG"
    t=$(echo "$line" | cut -d, -f2 | tr -d " " | sort -n | tail -1)  # hottest card (multi-GPU)
    if [ "${t:-0}" -ge "$LIMIT" ]; then
      echo "$(date -Is) TEMP $t >= $LIMIT -> killing tests" >> "$LOG"
      pkill -f "/opt/llm/llama.cpp-master/build|llama-bench|test-backend-ops|llama-perplexity|llama-speculative|llama-cli|llama-server|/opt/llm/kepler-bench/|/tmp/q8r2|/tmp/ggap"
      now=$(date +%s)
      if [ $((now - last_kill_note)) -ge 300 ]; then
        notify warning "gpu-rig: GPU at $t C >= $LIMIT C, watchdog killed the llama.cpp jobs"; last_kill_note=$now
      fi
    fi
    if [ "${t:-0}" -ge "$HARD" ]; then
      echo "$(date -Is) TEMP $t >= $HARD -> poweroff" >> "$LOG"
      notify critical "gpu-rig: GPU at $t C >= $HARD C after the job kill - watchdog is powering the box off"; sync; systemctl poweroff
    fi
  else
    fails=$((fails+1))
    echo "$(date -Is) nvidia-smi failed ($fails)" >> "$LOG"
    if [ "$fails" -ge 5 ]; then
      pkill -f "/opt/llm/llama.cpp-master/build|llama-bench|test-backend-ops|llama-perplexity|llama-speculative|llama-cli|llama-server|/opt/llm/kepler-bench/|/tmp/q8r2|/tmp/ggap"
      echo "$(date -Is) GPU unreachable -> poweroff" >> "$LOG"
      notify critical "gpu-rig: nvidia-smi failed 5x in a row (GPU off the bus?) - watchdog is powering the box off"; sync; systemctl poweroff
    fi
  fi
  sleep 2
done
