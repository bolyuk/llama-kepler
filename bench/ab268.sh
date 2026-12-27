# Full test at 400k with up to two drafts and a draft cache of 32768 cells, patches up to 0144
export MODEL=/opt/llm/models/qwen4/tmp-Mix-head.gguf; date +%T
BIG=2 NMAX=2 MTPCTX=32768 bash /opt/llm/tmp/reuse/fulltest.sh | grep -v QDONE; cp /tmp/fulltest.log /tmp/ab268.log; cp -r /tmp/fulltest /tmp/ab268-out
free -m | sed -n 2p; date +%T; echo QDONE
