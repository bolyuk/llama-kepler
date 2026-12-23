cd /opt/llm/llama.cpp-master; . /tmp/srv85.sh
git apply /tmp/plehost.diff
PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-server llama-bench -j 4 2>&1 | grep -E "error|Built target llama-server$"
XARGS="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -ub 1024 --spec-draft-n-ubatch 128"
srv h0 1 49152 "head_test head_test plepp" KG_PLE_HOST=0; srv h1 1 49152 "head_test head_test plepp"
echo QDONE
