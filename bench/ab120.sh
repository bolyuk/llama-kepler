# automatic draft length (KG_MTP_ADAPT, default 0.75) with the v3 head against stock with 1 draft
cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH
git checkout -q common tools && git apply /tmp/adaptwin.diff && cmake --build build-rig --target llama-server llama-bench llama-cli -j 4 2>&1 | grep -E "error|Built target llama-server$"
eval "$(sed -n '/^R=/p;/^srvm()/,/^}/p' /opt/llm/tmp/i8r/ab117.sh)"
srvm adapt.75 Mix-q4k-mtp-v3.gguf 2
srvm stock-1 Mix-q4k.gguf 1
srvm adapt.85 Mix-q4k-mtp-v3.gguf 2 KG_MTP_ADAPT=0.85
srvm adapt.65 Mix-q4k-mtp-v3.gguf 2 KG_MTP_ADAPT=0.65
export GT_THINK=1; srvm adapt.75-think Mix-q4k-mtp-v3.gguf 2; srvm stock-1-think Mix-q4k.gguf 1; unset GT_THINK
srvm adapt.75b Mix-q4k-mtp-v3.gguf 2
. /tmp/srv85.sh
XARGS="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -ub 1024 --spec-draft-n-ubatch 128"
srv windef 1 40960 wintest KG_MTP_SAM=0 KG_Q8R_EXACT=0
echo QDONE
