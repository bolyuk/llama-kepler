. /tmp/srv85.sh
XARGS="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -ub 1024 --spec-draft-n-ubatch 128"
srv ple 1 49152 "plepp"
free -m | head -2; lsblk -d -o NAME,ROTA,MODEL,SIZE | head; echo QDONE
