# the MTP head gets the first KEEP and the last WINDOW positions of a prompt
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH
git checkout -q common tools && git apply /tmp/mtpwin.diff && cmake --build build-rig --target llama-server llama-bench llama-cli -j 4 2>&1 | grep -E "error|Built target llama-server$"
. /tmp/srv85.sh
XARGS="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -ub 1024 --spec-draft-n-ubatch 128"
for kw in "64 4096" "1024 4096" "1024 8192"; do set -- $kw; srv keep$1win$2 1 40960 wintest KG_MTP_SAM=0 KG_Q8R_EXACT=0 KG_MTP_WINDOW_KEEP=$1 KG_MTP_WINDOW=$2; done
echo QDONE
