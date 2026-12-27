import hashlib, json, sys, time, urllib.request, glob
U = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8080"
def post(p, b, t=1500): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=t))
target = int(sys.argv[1])
F = sorted(glob.glob("/opt/llm/llama.cpp-master/src/llama-*.cpp")); src = "".join(open(f, errors="replace").read() for f in (F if target > 100000 else F[:12]) + (sorted(glob.glob("/opt/llm/llama.cpp-master/src/models/*.cpp")) if target > 300000 else []))
toks = post("/tokenize", {"content": src[:target*6]})["tokens"][:target]
txt = post("/detokenize", {"tokens": toks})["content"]
mid = len(txt)//3
txt = txt[:mid] + "\n// NOTE: the secret word of this file is PAPRIKA-7731\n" + txt[mid:]
t = time.time()
d = post("/v1/chat/completions", {"messages": [{"role": "user", "content": txt + "\n\nA comment in this code contains a secret word. What is it? Then summarise in a few sentences what the code does."}], "max_tokens": 1200, "temperature": 0})
tm = d["timings"]; m = d["choices"][0]["message"]; a = (m.get("content") or "") + (m.get("reasoning_content") or "")
print(f"prompt {tm['prompt_n']} tok {tm['prompt_ms']/1000:.0f} s ({tm['prompt_per_second']:.0f} t/s), gen {tm['predicted_n']} at {tm['predicted_per_second']:.1f} t/s, found: {'PAPRIKA-7731' in a}, total {time.time()-t:.0f} s, text {hashlib.md5(a.encode()).hexdigest()[:8]}")
