# merged against split graphs without the limit of captured graphs
sed -e '/git reset/d;/cmake/d;/PIPESTATUS/d' -e 's/KG_GRAPH_MEM_LOG=1/KG_GRAPH_MEM_LOG=1 KG_GRAPH_MAX_INST=${LIM:-0}/; s/ab166/ab167/g' /opt/llm/tmp/i8r/ab166.sh > /tmp/ab167b.sh; sed -i 's/^echo QDONE//' /tmp/ab167b.sh
V="1 0 1 0" bash /tmp/ab167b.sh
grep -a "limit_instances: device 0" /tmp/ab167-1.log | head -40 | cut -c1-150
echo QDONE
