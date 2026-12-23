sed -n '1,/^O=/p' /opt/llm/tmp/i8r/ab85.sh | grep -v '^O=' > /tmp/srv85.sh; . /tmp/srv85.sh
O=KG_QSA_COMPACT
srv hoff 1 32768 "lp_test" $O=0 KG_HC_FUSE=0
srv hon 1 32768 "lp_test" $O=1 KG_HC_FUSE=0
srv off 1 32768 "lp_test" $O=0
srv on 1 32768 "lp_test" $O=1
for p in "hoff hon" "hoff off" "off on"; do echo "== $p"; python3 $R/lp_cmp.py $p; done
echo QDONE
