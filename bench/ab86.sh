sed -n '1,/^O=/p' /opt/llm/tmp/i8r/ab85.sh | grep -v '^O=' > /tmp/srv85.sh; . /tmp/srv85.sh
O=KG_QSA_COMPACT
srv off 1 32768 "lp_test" $O=0
srv offb 1 32768 "lp_test" $O=0
srv on 1 32768 "lp_test" $O=1
srv off40 1 40960 "lp_test" $O=0
for p in "off offb" "off on" "off off40"; do echo "== $p"; python3 $R/lp_cmp.py $p; done
echo QDONE
