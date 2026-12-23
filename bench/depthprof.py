"""Kernel profile of the generation alone at a given prompt length: switches kprof3 on (KPROF_TRIG file) after the first tokens of a
streamed answer and off again after the wanted number. usage: depthprof.py <url> <prompt tokens> <trigger file> [tokens]"""
import glob, json, os, sys, time, urllib.request
U, N, F = sys.argv[1], int(sys.argv[2]), sys.argv[3]; G = int(sys.argv[4]) if len(sys.argv) > 4 else 150
def post(p, b): return urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=2400)
src = "".join(open(f, errors="replace").read() for f in sorted(glob.glob("/opt/llm/llama.cpp-master/src/llama-*.cpp"))[:12])
t = json.load(post("/tokenize", {"content": src[:N*6 + 1000]}))["tokens"][:N]; txt = json.load(post("/detokenize", {"tokens": t}))["content"]
r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": txt + "\n\nExplain in detail what this code does."}], "max_tokens": G + 60, "temperature": 0, "stream": True})
n = 0; t0 = time.time(); a = b = 0; T = None
for l in r:
    if not l.startswith(b"data: {"): continue
    d = json.loads(l[6:]); T = d.get("timings", T)
    if not d.get("choices"): continue
    x = d["choices"][0].get("delta", {})
    if not (x.get("content") or x.get("reasoning_content")): continue
    n += 1
    if n == 20: open(F, "w").close(); a = time.time()
    if n == 20 + G: os.remove(F); b = time.time()
if os.path.exists(F): os.remove(F)
print(f"prompt {T['prompt_n']} tok, {n} pieces, {G} of them profiled in {b-a:.1f} s; {T['predicted_per_second']:.1f} t/s with the profiler")
