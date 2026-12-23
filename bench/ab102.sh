cd /opt/llm/llama.cpp-master; . /tmp/srv85.sh
Q8="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"; MM="--mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024"
XARGS="$Q8"
srv O 1 32768 "lp_deep" KG_HC_FUSE=0; srv o1 1 49152 "head_test head_test"
git -c user.name=Claude -c user.email=claude@bolyuk.org am -q /tmp/0089.patch && git log --oneline -1
PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-bench llama-server llama-cli llama-speculative-simple llama-perplexity -j 4 2>&1 | grep -E "error|warning: v|Built target llama-server$"
srv N 1 32768 "lp_deep" KG_HC_FUSE=0; srv n1 1 49152 "head_test head_test"
echo "== O N"; python3 $R/lp_cmp.py O N
XARGS="$Q8 $MM -ub 1024 --spec-draft-n-ubatch 128"
srv s100 1 102400 "head_test stress lt98 stress mem1 state_test head_test"
echo QDONE
