#!/bin/bash
# Logic test of gpu-watchdog.sh with stubs. Refuses to run outside its own PID namespace (it kills processes by name).
[ $$ -le 3 ] || { echo "run it with: unshare --pid --fork --mount-proc bash test.sh"; exit 1; }
cd "$(dirname "$0")" || exit 1
echo "processes visible here: $(ls /proc | grep -cE '^[0-9]+$')"
export T=$PWD/t; rm -rf "$PWD/t" "$PWD/stub"; mkdir t stub
cat > stub/nvidia-smi <<'E'
#!/bin/bash
case "$*" in *compute-apps*) cat $T/gpupids;; *utilization*) cat $T/util;; *) [ -e $T/dead ] && exit 1; echo "ts, $(cat $T/temp), 100 W"; echo "ts, 50, 90 W";; esac
E
cat > stub/systemctl <<'E'
#!/bin/bash
[ "$2" = is-active ] && { [ -e $T/active ]; exit; }
echo "systemctl $*" >> $T/calls
E
cat > stub/curl <<'E'
#!/bin/bash
case "$*" in *slots*) exit $(cat $T/curlrc);; *) echo "notify: $(echo "$*" | grep -o 'summary.*')" >> $T/calls;; esac
E
chmod +x stub/*
echo 60 > t/temp; echo 100 > t/util; echo 0 > t/curlrc; touch t/active t/calls
bash -c 'trap "" TERM; while :; do sleep 0.5; done' & J1=$!
sleep 300 & J2=$!
printf '%s\n%s\n' $J1 $J2 > t/gpupids
cp /bin/sleep stub/llama-fake; stub/llama-fake 300 & J3=$!   # found by its executable
bash -c 'exec -a "journalctl -u llama-server" sleep 300' & J4=$!   # only mentions the name: must survive
PATH=$PWD/stub:$PATH LOG=$T/log RELAY=http://stub/ KILL_AFTER=5 HANG_POLL=1 HANG_BUSY=6 HANG_ANY=14 bash gpu-watchdog.sh &
show() { echo "-- $1"; cat t/calls; : > t/calls; }
state() { for j in $J1 $J2 $J3 $J4; do kill -0 $j 2>/dev/null && echo "job $j alive" || echo "job $j dead"; done; }
sleep 5; show "cool and healthy (expect nothing)"; state
echo 83 > t/temp; sleep 3; echo 70 > t/temp; sleep 8; show "83 C for 3 s (expect stop + note, three dead, the last alive)"; state
echo 28 > t/curlrc; sleep 9; echo 0 > t/curlrc; show "no answer, card busy (expect one restart)"
sleep 2; echo 0 > t/util; echo 28 > t/curlrc; sleep 10; show "no answer, cards idle, 10 s (expect nothing)"
sleep 7; echo 0 > t/curlrc; show "17 s (expect one restart)"
rm t/active; echo 28 > t/curlrc; echo 100 > t/util; sleep 9; show "unit inactive (expect nothing)"
echo '[N/A]' > t/temp; sleep 14; show 'temperature N/A (expect one stop + note)'; echo 60 > t/temp
touch t/dead; sleep 14; show "nvidia-smi dead (expect poweroff)"
grep -v '^ts' t/log
