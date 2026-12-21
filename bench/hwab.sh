#!/bin/bash
# Baseline after Xeon E3-1220 v2 + 16 GB swap (KG_Q8R_EXACT=0 = patch 0070) and A/B of WIP 0071 (KG_Q8R_EXACT=1).
M=/opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
B="env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0"
cd /opt/llm/llama.cpp-master
for v in 0 1 0 1; do
  echo "== bench e$v"
  $B KG_Q8R_EXACT=$v build-rig/bin/llama-bench -m $M -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -p 4,512 -n 128 -r 3 2>/dev/null | grep -E "tg128|pp4|pp512"
done
echo DONE_BENCH
cd /opt/llm/llama-kepler/bench
P1="Write a detailed explanation of how a hash table works, including collision resolution strategies and their trade-offs."
P2="Write a Python function that parses an INI file into a nested dict, with error handling and unit tests."
P3="Tell a short story about a lighthouse keeper who discovers a message in a bottle."
P4="Объясни подробно, как работает протокол TCP: установка соединения, управление потоком и контроль перегрузки."
P5="Write a bash script that backs up a directory to a remote server with rsync, rotates old backups and logs errors."
P6="List the main causes of the French Revolution and explain each of them in two or three sentences."
for pi in 1 2 3 4 5 6; do
  eval P=\$P$pi
  for v in 0 1; do
    echo "== p$pi e$v"
    PROMPT="$P" SM=tensor TS=50/50 bash mtprun.sh e$v KG_MTP_SKETCH=1 KG_Q8R_EXACT=$v
    md5sum < /tmp/mtp-e$v.out
  done
done
echo DONE_CLI
for v in 0 1; do
  echo "== srv-mtp e$v"; SRVENV="KG_MTP_SKETCH=1 KG_Q8R_EXACT=$v" bash /opt/llm/tmp/srvhash.sh m$v --spec-type draft-mtp --spec-draft-n-max 1
  echo "== srv-plain e$v"; SRVENV="KG_MTP_SKETCH=1 KG_Q8R_EXACT=$v" bash /opt/llm/tmp/srvhash.sh p$v
done
echo DONE_ALL
