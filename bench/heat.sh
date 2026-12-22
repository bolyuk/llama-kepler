# temperature / fan log around a load script (load.sh, writes ALLDONE to load.txt); stops the load at 78 C
R=/opt/llm/tmp/reuse; L=$R/heat.csv; h=$(dirname $(grep -l '^nct6776$' /sys/class/hwmon/hwmon*/name)); c=$(dirname $(grep -l '^coretemp$' /sys/class/hwmon/hwmon*/name))
rm -f $L $R/load.txt; bash $R/load.sh > /dev/null 2>&1 & 
t0=$(date +%s)
while :; do
  g=$(nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,fan.speed --format=csv,noheader,nounits | tr -d ' ' | paste -sd,)
  echo "$(( $(date +%s)-t0 )),$g,$(cat $h/fan1_input),$(cat $h/fan4_input),$(( $(cat $c/temp1_input)/1000 ))" >> $L
  m=$(echo $g | awk -F, '{print ($1>$5)?$1:$5}')
  if [ "$m" -ge 78 ]; then echo "STOP at $m C" >> $L; pkill -x bash -f load.sh; pkill -x llama-server; break; fi
  grep -q ALLDONE $R/load.txt 2>/dev/null && break
  sleep 5
done; echo HEATDONE >> $L
