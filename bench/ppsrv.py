"""Speed of one prompt of N tokens in llama-server, 4 tokens of answer. usage: ppsrv.py <url> <tokens>"""
import glob, json, sys, urllib.request
U, N = sys.argv[1], int(sys.argv[2])
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
src = "".join(open(f, errors="replace").read() for f in sorted(glob.glob("/opt/llm/llama.cpp-master/src/llama-*.cpp"))[:8])
tok = post("/tokenize", {"content": src})["tokens"][:N]
t = post("/completion", {"prompt": tok, "n_predict": 4, "temperature": 0, "cache_prompt": False})["timings"]
print("  %d tokens, %.2f s, %.1f t/s" % (t["prompt_n"], t["prompt_ms"]/1000, t["prompt_per_second"]), flush=True)
