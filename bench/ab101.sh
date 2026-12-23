cd /opt/llm/llama.cpp-master; git status --short | grep -v kgsbp
PATH=/opt/llm/cuda-11.8/bin:$PATH cmake --build build-rig --target llama-server -j 4 2>&1 | grep -E "error|Built target llama-server$"
. /tmp/srv85.sh
Q8="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"; MM="--mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024"
XARGS="$Q8 -ub 1024 --spec-draft-n-ubatch 128"
srv v49 1 49152 "mem1 one mem1 lt38 mem1"
XARGS="$Q8 $MM -ub 1024 --spec-draft-n-ubatch 128"
srv v100 1 102400 "mem1 head_test mem1 img1 lt98 mem1 img1 state_test vary mem1 head_test mem1"
echo QDONE
