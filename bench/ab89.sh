sed -n '1,/^O=/p' /opt/llm/tmp/i8r/ab85.sh | grep -v '^O=' > /tmp/srv85.sh; . /tmp/srv85.sh
sed -i 's/ --host 127/ $XARGS --host 127/' /tmp/srv85.sh; . /tmp/srv85.sh
cat > $R/lt54.py <<'P'
import subprocess, sys
subprocess.run([sys.executable, "/opt/llm/tmp/reuse/longtest.py", "54000", sys.argv[1]])
P
cat > $R/img1.py <<'P'
import subprocess, sys
subprocess.run([sys.executable, "/opt/llm/tmp/reuse/imgtest.py", "512", "384", sys.argv[1]])
P
XARGS="--mmproj /opt/llm/models/qwen4/mmproj/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 1024"
srv c56 1 57344 "img1 lt54 img1 state_test"
echo QDONE
