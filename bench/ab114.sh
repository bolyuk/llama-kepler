cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH
git apply --check /tmp/mtpwin.diff && git apply /tmp/mtpwin.diff && cmake --build build-rig --target llama-server llama-bench llama-cli -j 4 2>&1 | grep -E "error|Built target llama-server$"
. /tmp/srv85.sh
XARGS="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -ub 1024 --spec-draft-n-ubatch 128"
for w in 0 8192 4096 2048; do srv win$w 1 40960 wintest KG_MTP_SAM=0 KG_Q8R_EXACT=0 KG_MTP_WINDOW=$w; done
echo QDONE
