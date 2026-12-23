# first + last tokens for the draft head, the 128-block threshold, then a log of (p1, p2, accepted) per round of v3 with 2 drafts
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH
git checkout -q common tools && git apply /tmp/mtplog.diff && cmake --build build-rig --target llama-server llama-bench llama-cli -j 4 2>&1 | grep -E "error|Built target llama-server$"
bash /opt/llm/tmp/reuse/qsa/run.sh idxpp 20
eval "$(sed -n '/^R=/p;/^srvm()/,/^}/p' /opt/llm/tmp/i8r/ab117.sh)"
srvm v3log Mix-q4k-mtp-v3.gguf 2 KG_MTP_LOG=1
export GT_THINK=1; srvm v3logthink Mix-q4k-mtp-v3.gguf 2 KG_MTP_LOG=1; srvm stock-1-think Mix-q4k.gguf 1; unset GT_THINK
grep -c MTPR /tmp/ab117-v3log.log /tmp/ab117-v3logthink.log
. /tmp/srv85.sh
XARGS="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -ub 1024 --spec-draft-n-ubatch 128"
for kw in "64 4096" "1024 4096" "1024 8192"; do set -- $kw; srv keep$1win$2 1 40960 wintest KG_MTP_SAM=0 KG_Q8R_EXACT=0 KG_MTP_WINDOW_KEEP=$1 KG_MTP_WINDOW=$2; done
srv qsapp128 1 40960 wintest KG_MTP_SAM=0 KG_Q8R_EXACT=0 KG_QSA_PP=128
echo QDONE
