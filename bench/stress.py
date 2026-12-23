# many prompt lengths, image sizes and depths; prints the VRAM after each block
import json, urllib.request, random, glob, sys, subprocess, time
random.seed(11); U = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080") + "/v1/chat/completions"
src = "".join(open(f, errors="replace").read() for f in sorted(glob.glob("/opt/llm/llama.cpp-master/src/llama-*.cpp"))[:20])
R = "/opt/llm/tmp/reuse/"
def mem(): return subprocess.run("nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader,nounits | tr '\\n' ' '", shell=True, capture_output=True, text=True).stdout
def ask(msgs, n, temp=0.7):
    b = {"messages": msgs, "max_tokens": n, "temperature": temp}
    d = json.load(urllib.request.urlopen(urllib.request.Request(U, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1500))
    m = d["choices"][0]["message"]; return (m.get("content") or ""), d["timings"]
print("start", mem(), flush=True)
for rnd in range(4):
    for i in range(20):
        n = random.choice([10, 60, 300, 1000, 2500, 4000, 7000, 20000, 45000]) + random.randrange(997); s = random.randrange(len(src) - n)
        ask([{"role": "user", "content": src[s:s+n] + "\nExplain this code."}], random.randrange(20, 200), random.choice([0, 0.7]))
    print("prompts", rnd, mem(), flush=True)
    for w, h in random.sample([(320, 200), (640, 480), (1024, 768), (1600, 1200), (300, 900), (1920, 400)], 2):
        o = subprocess.run([sys.executable, R + "imgtest.py", str(w), str(h), sys.argv[1]], capture_output=True, text=True).stdout
        print("  ", o.split("\n")[0], mem(), flush=True)
    h = [] # a chat that grows by turns
    for i in range(8):
        n = random.randrange(200, 14000); s = random.randrange(len(src) - n)
        h.append({"role": "user", "content": src[s:s+n] + "\nWhat is this part for?"})
        a, tm = ask(h, 150); h.append({"role": "assistant", "content": a or "ok"})
    print("chat", rnd, mem(), round(tm["predicted_per_second"], 1), "t/s", flush=True)
