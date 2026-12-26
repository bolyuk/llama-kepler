"""Generation speed over several thousand tokens at depth. usage: kvstep.py <url> <prompt tokens> <tokens>"""
import glob, hashlib, json, sys, urllib.request
U, N, G = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800))
src = "".join(open(f, errors="replace").read() for f in sorted(glob.glob("/opt/llm/llama.cpp-master/src/llama-*.cpp"))[:12 if N <= 100000 else None])
r = post("/completion", {"prompt": post("/tokenize", {"content": src})["tokens"][:N], "n_predict": G, "temperature": 0, "ignore_eos": True, "cache_prompt": False}); t = r["timings"]
print("  prompt %d at %.0f t/s, %d tokens at %.2f t/s, drafts %s of %s, text %s" % (t["prompt_n"], t["prompt_per_second"], t["predicted_n"], t["predicted_per_second"], t.get("draft_n_accepted"), t.get("draft_n"), hashlib.md5(r["content"].encode()).hexdigest()[:8]))
