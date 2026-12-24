#!/bin/bash
# Logs K40 temp/power/clocks every 2 s and protects the cards and the server:
#  - temp >= LIMIT: stop llama-server.service (it stays stopped) and SIGTERM every llama.cpp / CUDA job; what is still alive
#    KILL_AFTER s later gets SIGKILL (a job that waits for the other card in a kernel does not react to SIGTERM).
#  - last resort (owner asked 2026-12-14: on power/card trouble rather shut things down): temp >= HARD (still heating after
#    the kill, e.g. dead fan/airflow) or nvidia-smi failing 5x in a row (GPU off the bus / Xid) -> power off this host.
#  - hang without heat (owner asked 2026-12-23): llama-server.service takes connections but does not answer /slots, which goes
#    through its main loop. With a card busy all the time: HANG_BUSY s; otherwise HANG_ANY s (an image on the CPU blocks the
#    main loop for ~70 s with idle cards). -> restart of the unit; its StartLimit (3 per 10 min) stops a restart loop.
LIMIT=${LIMIT:-82}
HARD=${HARD:-90}
KILL_AFTER=${KILL_AFTER:-10}
HANG_BUSY=${HANG_BUSY:-180}
HANG_ANY=${HANG_ANY:-900}
HANG_POLL=${HANG_POLL:-15}
UNIT=${UNIT:-llama-server.service}
SLOTS=${SLOTS:-http://127.0.0.1:8080/slots}
LOG=${LOG:-/opt/llm/gpu-watchdog.log}
# Matrix + ntfy via the Grafana-webhook relay on CT125 (best effort, 5 s max) -> the owner learns why the box vanished.
# Set RELAY in the unit; empty = no alerts, only the log.
RELAY=${RELAY:-}
# matched against the path of the executable, not the command line: `journalctl -u llama-server` must survive
JOBS='/llama-[a-z-]*$|/test-backend-ops$|^/opt/llm/llama.cpp-master/build|^/opt/llm/kepler-bench/|^/tmp/q8r2|^/tmp/ggap'

log() { echo "$(date -Is) $*" >> "$LOG"; }
[ -n "$RELAY" ] || log "RELAY is not set: no alerts will be sent"
notify() {  # $1 severity, $2 summary
  [ -n "$RELAY" ] || return 0
  curl -s -m 5 -o /dev/null -H 'Content-Type: application/json' -X POST "$RELAY" -d "{\"status\":\"firing\",\"alerts\":[{\"labels\":{\"alertname\":\"GPU rig watchdog\",\"severity\":\"$1\",\"area\":\"gpu\"},\"annotations\":{\"summary\":\"$2\"}}]}" || true
}
job_pids() {
  local d e
  { for d in /proc/[0-9]*; do e=$(readlink "$d/exe" 2>/dev/null) && [[ ${e% (deleted)} =~ $JOBS ]] && echo "${d#/proc/}"; done
    timeout 10 nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null; } | grep -xE '[0-9]+' | sort -un
}
start_of() { sed 's/^.*) //' "/proc/$1/stat" 2>/dev/null | cut -d' ' -f20; }  # start time: tells a reused pid apart

declare -A termed  # pid -> "<time of SIGTERM> <start time of the process>"
term_jobs() {
  systemctl --no-block stop "$UNIT"
  local p
  for p in $(job_pids); do
    kill -TERM "$p" 2>/dev/null
    [ -n "${termed[$p]}" ] || termed[$p]="$(date +%s) $(start_of "$p")"
  done
}
kill_leftovers() {
  local p at st now; now=$(date +%s)
  for p in "${!termed[@]}"; do
    read -r at st <<< "${termed[$p]}"
    if [ -z "$st" ] || [ "$(start_of "$p")" != "$st" ]; then unset "termed[$p]"; continue; fi
    if [ $((now - at)) -ge "$KILL_AFTER" ]; then log "pid $p still alive ${KILL_AFTER} s after SIGTERM -> SIGKILL"; kill -KILL "$p" 2>/dev/null; termed[$p]="$now $st"; fi
  done
}

hang_loop() {
  local since=0 busy=1 rc now u why
  while sleep "$HANG_POLL"; do
    if ! systemctl -q is-active "$UNIT"; then since=0; busy=1; continue; fi
    curl -s -m 10 -o /dev/null "$SLOTS"; rc=$?
    if [ $rc -ne 28 ]; then since=0; busy=1; continue; fi  # an answer (503 while loading too) or no listener yet
    now=$(date +%s); [ $since -ne 0 ] || since=$now
    u=$(timeout 20 nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)
    [ "${u:-0}" -ge 90 ] 2>/dev/null || busy=0
    why=""
    if [ $busy = 1 ] && [ $((now - since)) -ge "$HANG_BUSY" ]; then why="a card busy all the time"; fi
    if [ $((now - since)) -ge "$HANG_ANY" ]; then why="cards not busy all the time"; fi
    if [ -n "$why" ]; then
      log "HANG $UNIT: no answer for $((now - since)) s, $why -> restart"
      notify warning "gpu-rig: llama-server did not answer for $((now - since)) s ($why), watchdog restarts it"
      timeout 120 systemctl restart "$UNIT" || log "restart of $UNIT failed"
      since=0; busy=1
    fi
  done
}
hang_loop &

fails=0
blind=0
last_kill_note=0
while true; do
  if line=$(timeout 20 nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,pstate,clocks_throttle_reasons.active --format=csv,noheader) && [ -n "$line" ]; then
    fails=0
    echo "$line" >> "$LOG"
    t=$(echo "$line" | cut -d, -f2 | tr -d " " | grep -xE '[0-9]+' | sort -n | tail -1)  # hottest card (multi-GPU)
    if [ "$(echo "$line" | cut -d, -f2 | tr -d " " | grep -cvxE '[0-9]+')" -gt 0 ]; then blind=$((blind+1)); else blind=0; fi
    if [ "$blind" -eq 5 ]; then  # a card without a readable temperature for 10 s: nothing may run on it
      log "temperature not readable: $(echo "$line" | cut -d, -f2 | paste -sd/) -> stopping jobs"
      term_jobs; notify warning "gpu-rig: a GPU temperature is not readable, watchdog stopped llama-server and all GPU jobs"
    fi
    if [ "${t:-0}" -ge "$LIMIT" ]; then
      log "TEMP $t >= $LIMIT -> stopping jobs"
      term_jobs
      now=$(date +%s)
      if [ $((now - last_kill_note)) -ge 300 ]; then
        notify warning "gpu-rig: GPU at $t C >= $LIMIT C, watchdog stopped llama-server and all GPU jobs. The server stays down: sudo systemctl start llama-server"; last_kill_note=$now
      fi
    fi
    if [ "${t:-0}" -ge "$HARD" ]; then
      log "TEMP $t >= $HARD -> poweroff"
      notify critical "gpu-rig: GPU at $t C >= $HARD C after the job kill - watchdog is powering the box off"; sync; systemctl poweroff
    fi
  else
    fails=$((fails+1))
    log "nvidia-smi failed ($fails)"
    if [ "$fails" -ge 5 ]; then
      term_jobs
      log "GPU unreachable -> poweroff"
      notify critical "gpu-rig: nvidia-smi failed 5x in a row (GPU off the bus?) - watchdog is powering the box off"; sync; systemctl poweroff
    fi
  fi
  kill_leftovers
  sleep 2
done
