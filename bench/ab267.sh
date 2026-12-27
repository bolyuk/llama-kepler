# What does a full draft cache cost? 20000 tokens in one answer with a cache of 16384 cells, against one as large as that of the target. Same build as ab266.sh
cd /opt/llm/llama.cpp-master; C=/opt/llm/cuda-11.8; Q=/opt/llm/models/qwen4; U=http://127.0.0.1:8099
export LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib
for v in 16384 0; do echo "== draft cache $v $(date +%T)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 KG_MTP_CTX=$v build-rig/bin/llama-server -m $Q/tmp-Mix-head.gguf -a q -ot per_layer_token_embd=CPU -ngl 99 -sm tensor -ts 50/50 -fa 1 -c 102400 -np 1 \
    -ub 1024 --spec-draft-n-ubatch 256 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --host 127.0.0.1 --port 8099 --spec-type draft-mtp --spec-draft-n-max 2 > /tmp/ab267-$v.log 2>&1 &
  pid=$!; for i in $(seq 1 400); do curl -sf $U/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 - $U <<'P'
import hashlib, json, sys, time, urllib.request
def ask(m, n, eos):
    b = {"messages": m, "max_tokens": n, "temperature": 0, "stream": True, "ignore_eos": eos, "timings_per_token": True}
    r = urllib.request.urlopen(urllib.request.Request(sys.argv[1] + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600)
    T = []; txt = ""; think = ""
    for l in r:
        if not l.startswith(b"data: {"): continue
        d = json.loads(l[6:]); t = d.get("timings")
        for c in d.get("choices", []): txt += c["delta"].get("content") or ""; think += c["delta"].get("reasoning_content") or ""
        if t: T.append((t["predicted_n"], t["predicted_ms"], t.get("draft_n", 0), t.get("draft_n_accepted", 0)))
    return T, txt, think
m = [{"role": "user", "content": "Write a very long novel about a lighthouse keeper, chapter after chapter, at least 20000 words. Do not stop early."}]
T, txt, think = ask(m, 20000, True)
p = (0, 0, 0, 0)
for lim in range(1000, 20001, 1000):
    c = [x for x in T if x[0] <= lim][-1]; n = c[0] - p[0]
    print(f"to {lim}: {1000*n/(c[1]-p[1]):.1f} t/s, accepted {c[3]-p[3]} of {c[2]-p[2]}"); p = c
print("text", hashlib.md5((think + txt).encode()).hexdigest()[:8])
m += [{"role": "assistant", "content": txt}, {"role": "user", "content": "Summarise the novel in five sentences."}]
for i in range(2): T, a, b = ask(m, 600, False); print(f"next turn: {T[-1][0]} tokens, {1000*T[-1][0]/T[-1][1]:.1f} t/s, text", hashlib.md5((b + a).encode()).hexdigest()[:8], a[:90].replace("\n", " "))
P
  grep -a "draft cache full" /tmp/ab267-$v.log | cut -c1-200; echo "errors $(grep -acE 'CUDA error|ASSERT|out of memory|cannot roll|failed rc' /tmp/ab267-$v.log), $(nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | tr '\n' ' ')"
  kill $pid; wait $pid 2>/dev/null
done
date +%T; echo QDONE
