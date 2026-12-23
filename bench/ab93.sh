sed -n '1,/^O=/p' /opt/llm/tmp/i8r/ab85.sh | grep -v '^O=' > /tmp/srv85.sh; sed -i 's/ --host 127/ $XARGS --host 127/' /tmp/srv85.sh; . /tmp/srv85.sh
cat > $R/lt38.py <<'P'
import subprocess, sys
subprocess.run([sys.executable, "/opt/llm/tmp/reuse/longtest.py", "38000", sys.argv[1]])
P
srv r16 1 8192 "lp_test" KG_HC_FUSE=0
echo "== r32 r16"; python3 $R/lp_cmp.py r32 r16
Q8="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"
XARGS="$Q8"; srv pp0 1 49152 "lt38" KG_FA_SPARSE_PP=0; srv pp4 1 49152 "lt38" KG_FA_SPARSE_PP=4; srv pp2 1 49152 "lt38" KG_FA_SPARSE_PP=2
XARGS=""; srv f16pp4 1 49152 "lt38" KG_FA_SPARSE_PP=4
echo QDONE
