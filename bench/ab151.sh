# profile of a draft round at 1k context, build 0105: site kernel on and off
for v in 0 1; do
sed "s/for n in 1000 95000; do\$/for n in 1000; do/; s/^echo QDONE\$//; s#O=/opt/llm/tmp/prof98#O=/opt/llm/tmp/prof105-$v#; s/KG_Q8R_EXACT=0/KG_Q8R_EXACT=0 KG_HC_SITE=$v/" /opt/llm/tmp/i8r/ab134.sh > /tmp/ab151b.sh; bash /tmp/ab151b.sh
done
echo QDONE
