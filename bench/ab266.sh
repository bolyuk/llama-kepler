# A draft cache smaller than that of the target (bench/draftctx.diff) and 400k (bench/topk400.diff). Expects a clean tree of 0142 with both applied and built in build-rig
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; Q=/opt/llm/models/qwen4; U=http://127.0.0.1:8099; H=/opt/llm/tmp/i8r
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib
grep -q KG_MTP_CTX common/speculative.cpp && grep -q 'ncols <= 131072' ggml/src/ggml-cuda/top-k.cu || { echo "patches missing"; echo QDONE; exit 1; }
start() { t=$1; c=$2; n=$3; shift 3; X=; [ $c -gt 102400 ] && X="--cache-ram 0 --ctx-checkpoints 4"; echo "== $t $(date +%T)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 "$@" build-rig/bin/llama-server -m $Q/tmp-Mix-head.gguf -a q -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c $c -np 1 \
    -ub 1024 --spec-draft-n-ubatch 256 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 $X --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max $n > /tmp/ab266-$t.log 2>&1 &
  pid=$!; for i in $(seq 1 600); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || { echo "server gone"; tail -5 /tmp/ab266-$t.log; return 1; }; sleep 1; done; mem; }
mem() { nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' '; free -m | awk '/Mem/ {print "host RAM available " $7 " MiB"}'; }
stop() { mem; echo "errors $(grep -acE 'CUDA error|ASSERT|out of memory' /tmp/ab266-$t.log), draft cache full $(grep -ac 'draft cache full' /tmp/ab266-$t.log) times"; kill $pid; wait $pid 2>/dev/null; }
# a text of 14000 tokens: the speed per 2000 tokens shows what a trim costs
long() { python3 - $U <<'P'
import json, sys, time, urllib.request
b = {"messages": [{"role": "user", "content": "Write a very long novel about a lighthouse keeper, chapter after chapter, at least 20000 words. Do not stop early."}], "max_tokens": 14000, "temperature": 0, "stream": True, "ignore_eos": True}
r = urllib.request.urlopen(urllib.request.Request(sys.argv[1] + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600)
n = 0; t = None; o = []; last = {}
for l in r:
    if l.startswith(b"data: {"):
        last = json.loads(l[6:]); t = t or time.time(); n += 1
        if n % 1000 == 0: o.append(f"{time.time() - t:.1f}")
tm = last.get("timings", {})
print("long text:", tm.get("predicted_n"), "tokens,", round(tm.get("predicted_per_second", 0), 2), "t/s, accepted", tm.get("draft_n_accepted"), "of", tm.get("draft_n"), "- seconds at every 1000 events:", " ".join(o))
P
}
for v in 0 32768 16384; do start ctx$v 102400 2 KG_MTP_CTX=$v || continue
  python3 $H/draftlog.py $U /tmp/ab266-$t.log /opt/llm/tmp/rt-266-$t.txt > /tmp/ab266-$t.txt; awk '{s += $2; n++} END {printf "mean of %d kinds: %.2f t/s\n", n, s/n}' /tmp/ab266-$t.txt; long; stop; done
start big 409600 1 KG_MTP_CTX=32768 KG_KV_HOST=1 KG_KV_SLOT_MIB=300 && { python3 $H/tasks.py $U $H/tasks-266-long400.json long400 | tail -14; grep -aE 'prompt eval|  eval time' /tmp/ab266-big.log | head -30; stop; }
date +%T; echo QDONE
