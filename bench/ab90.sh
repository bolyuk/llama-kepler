sed -n '1,/^O=/p' /opt/llm/tmp/i8r/ab85.sh | grep -v '^O=' > /tmp/srv85.sh; sed -i 's/ --host 127/ $XARGS --host 127/' /tmp/srv85.sh; . /tmp/srv85.sh
srv f16 1 32768 "head_test"
XARGS="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"
srv q8 1 32768 "head_test state_test"
echo QDONE
