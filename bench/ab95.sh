sed -n '1,/^O=/p' /opt/llm/tmp/i8r/ab85.sh | grep -v '^O=' > /tmp/srv85.sh; sed -i 's/ --host 127/ $XARGS --host 127/' /tmp/srv85.sh; . /tmp/srv85.sh
cat > $R/lt86.py <<P
import subprocess, sys
subprocess.run([sys.executable, "/opt/llm/tmp/reuse/longtest.py", "86000", sys.argv[1]])
P
M="$Q/Qwen4-35B-A3B-abliterated-Mix-33G.gguf"
for v in 0 1 1 0; do echo "pp KG_FA_PP_ONE=$v"; env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_FA_PP_ONE=$v build-rig/bin/llama-bench -m $M -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -p 512,4096 -n 0 -r 3 2>/dev/null | grep pp; done
Q8="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"; MM="--mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024"
XARGS="$Q8 $MM"; srv c88 1 90112 "head_test img1 lt86 img1 state_test vary head_test"
echo QDONE
