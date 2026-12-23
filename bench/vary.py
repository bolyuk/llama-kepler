import json, urllib.request, random, glob, sys
random.seed(5); U = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080") + "/v1/chat/completions"
src = "".join(open(f, errors="replace").read() for f in sorted(glob.glob("/opt/llm/llama.cpp-master/src/llama-*.cpp"))[12:20])
for i in range(40):
    n = random.choice([40, 200, 700, 1500, 3000, 6000, 12000]) + random.randrange(97); s = random.randrange(len(src) - n)
    b = {"messages": [{"role": "user", "content": src[s:s+n] + "\nExplain this code."}], "max_tokens": random.randrange(30, 160), "temperature": random.choice([0, 0.7])}
    d = json.load(urllib.request.urlopen(urllib.request.Request(U, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300))
print("40 ok, last", round(d["timings"]["predicted_per_second"], 1), "t/s")
