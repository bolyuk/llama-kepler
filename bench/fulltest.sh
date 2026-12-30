#!/bin/bash
# The full production test: build of the committed tree, prompt speed, server speed, repeated prompts, short turns, a 98k prompt, restored
# checkpoints, aborted prompts, exact logits, chat turns, edits, images. Every check has a limit; the last line says PASS or FAIL.
# On the rig: [MODEL=file] [NMAX=2] [BIG=1: 256k, K/V in host RAM, a 240k prompt; 2: 400k, 380k] [MTPCTX=cells of the draft cache] bash fulltest.sh [tree]   Helper scripts of bench/ are expected in $R. The server must be stopped, nothing else may use the cards.
T=${1:-/opt/llm/llama.cpp-master}; C=/opt/llm/cuda-11.8; R=${R:-/opt/llm/tmp/reuse}; U=http://127.0.0.1:8099; L=/tmp/fulltest.log; O=/tmp/fulltest; mkdir -p $O
cd $T || exit 1
export PATH=$C/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID
FAILS=0; CTX=102400; LONG=98000; LIM="75.5 435 66"; X=; XA=
[ -n "$BIG" ] && { CTX=261888; LONG=240000; LIM="74 390 60"; X="KG_KV_HOST=1 KG_KV_SLOT_MIB=${SLOT_MIB:-300}"; XA="--cache-ram 0 --ctx-checkpoints 8"; } # 16 GB of host RAM
[ "$BIG" = 2 ] && { CTX=409600; LONG=380000; LIM="73 330 52"; }
[ -n "$MMTIER" ] && X="$X KG_MMPROJ_TIER=$MMTIER"
[ -n "$MTPCTX" ] && X="$X KG_MTP_CTX=$MTPCTX"
read MIN_DEC MIN_PP MIN_DEEP <<< "$LIM"
check() { # name, value, min or -, max or -
  if awk -v v="$2" -v a="$3" -v b="$4" 'BEGIN { exit !(v ~ /^-?[0-9.]+$/ && (a == "-" || v >= a) && (b == "-" || v <= b)) }'; then s=ok; else s=FAILED; FAILS=$((FAILS+1)); fi
  printf '%-7s %-34s %s (limits %s .. %s)\n' "$s" "$1" "${2:-none}" "$3" "$4"; }
finish() { [ $FAILS -eq 0 ] && echo "== PASS" || echo "== FAIL ($FAILS checks)"; echo QDONE; exit $((FAILS > 0)); }
pgrep -f 'llama-(server|bench)' > /dev/null && { echo "another llama process is running"; FAILS=1; finish; }
[ -z "$(git status --short -uno)" ] || { echo "tree not clean"; FAILS=1; finish; }
git log --oneline | head -1
cmake --build build-rig --target llama-server llama-bench -j 4 > $O/build.txt 2>&1 || { grep -E " error|rror:" $O/build.txt | head; FAILS=1; finish; }
B="env GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib"
M="-m ${MODEL:-/opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf} -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv ${CTV:-q8_0}"
(while sleep 5; do nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader,nounits | tr -d ' '; done > $O/smi.txt) & mon=$!
trap 'kill $mon $pid 2>/dev/null' EXIT
$B build-rig/bin/llama-bench $M -p 4096 -n 0 -r 3 -b 2048 -ub 1024 2>/dev/null | grep pp > $O/pp.txt
check "pp4096, t/s" "$(awk -F'|' '{split($(NF-1), a, " "); print a[1]}' $O/pp.txt)" 455 -
$B $X build-rig/bin/llama-server $M -a q -c $CTX -ub 1024 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0 -np 1 --reasoning-preserve --mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024 \
  $XA --spec-type draft-mtp --spec-draft-n-max ${NMAX:-1} --host 127.0.0.1 --port 8099 > $L 2>&1 & pid=$!
for i in $(seq 1 400); do curl -sf $U/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
run() { n=$1; shift; timeout 1800 python3 "$@" > $O/$n.txt 2>&1; }
run head  $R/head_test.py $U head;       check "decode, t/s" "$(grep TOTAL $O/head.txt | grep -oE '[0-9.]+ t/s' | cut -d' ' -f1)" $MIN_DEC -
run crash $R/crash2.py $U;               check "repeated prompts answered" "$(grep -c ' t/s ' $O/crash.txt)" 13 13
run turn  $R/turnfix.py $U 3000;         check "turn of 15 new tokens, ms" "$(sed -n 2p $O/turn.txt | grep -oE 'prompt [0-9]+' | cut -d' ' -f2)" - 350
run long  $R/longtest.py $LONG $U;       check "long prompt ($LONG), t/s" "$(grep -oE '\([0-9]+ t/s\)' $O/long.txt | tr -dc '0-9')" $MIN_PP -
                                         check "needle found" "$(grep -c 'found: True' $O/long.txt)" 1 1
                                         check "decode after it, t/s" "$(grep -oE 'at [0-9.]+ t/s' $O/long.txt | head -1 | cut -d' ' -f2)" $MIN_DEEP -
run ckpt  $R/ckpt.py $U;                 check "restored checkpoints, same text" "$(grep -E 'changed last|back two' $O/ckpt.txt | sed -n '1p;4p' | awk '{print $NF}' | sort -u | wc -l)" 1 1
run abort $R/cancel.py $U;               check "aborted prompts, same text" "$(grep -c 'texts equal' $O/abort.txt)" 1 1
run exact $R/exact.py $U;                check "same text with logprobs, all there" "$(awk '{ for (i = 1; i < NF; ++i) { if ($(i+1) == "tokens") n = $i; if ($i == "text") t = $(i+1) } } NR == 1 { t0 = t } NR == 2 { print (t == t0 && n > 0 && index($0, "(" n ") last -") > 0) }' $O/exact.txt)" 1 1
run vary  $R/vary.py $U;                 check "varied requests" "$(grep -oE '^[0-9]+ ok' $O/vary.txt | cut -d' ' -f1)" 40 40
run edit  $R/edittest.py $U e src/llama-context.cpp; check "edits, slowest, t/s" "$(grep -oE '[0-9.]+ t/s' $O/edit.txt | cut -d' ' -f1 | sort -n | head -1)" 100 -
run img   $R/imgloop.py $U 1;            check "images" "$(grep -oE '[0-9]+ ok' $O/img.txt | cut -d' ' -f1)" 30 30
check "errors in the server log" "$(grep -acE 'CUDA error|out of memory|ASSERT|cannot remove|cannot roll' $L)" 0 0
check "server still running" "$(kill -0 $pid 2>/dev/null && echo 1 || echo 0)" 1 1
check "most VRAM on a card, MiB" "$(cut -d, -f2 $O/smi.txt | sort -n | tail -1)" - 12150
check "hottest card, C" "$(cut -d, -f1 $O/smi.txt | sort -n | tail -1)" - 78
kill $pid; wait $pid 2>/dev/null
finish
