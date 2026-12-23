sed -n '1,/^O=/p' /opt/llm/tmp/i8r/ab85.sh | grep -v '^O=' > /tmp/srv85.sh; sed -i 's/ --host 127/ $XARGS --host 127/' /tmp/srv85.sh; . /tmp/srv85.sh
for n in 38 98; do cat > $R/lt$n.py <<P
import subprocess, sys
subprocess.run([sys.executable, "/opt/llm/tmp/reuse/longtest.py", "${n}000", sys.argv[1]])
P
done
Q8="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"; MM="--mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024"
XARGS="$Q8"
srv L1 1 32768 "lp_deep" KG_HC_FUSE=0; srv L0 1 32768 "lp_deep" KG_HC_FUSE=0 KG_QSA_LISTS=0
echo "== L0 L1"; python3 $R/lp_cmp.py L0 L1
srv m0 1 49152 "head_test lt38" KG_QSA_LISTS=0; srv m1 1 49152 "head_test lt38"
XARGS="$Q8 $MM"; srv c100 1 102400 "head_test img1 lt98 img1 state_test vary head_test"
echo QDONE
