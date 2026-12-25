"""A request aborted in the middle of a long prompt, then the same prompt again (cached start), against a fresh run. usage: cancel.py <url> [tokens]"""
import glob, json, sys, time, urllib.request
U, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30000
def post(p, b, t=900): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=t))
src = "".join(open(f, errors="replace").read() for f in sorted(glob.glob("/opt/llm/llama.cpp-master/src/llama-*.cpp"))[:12])
tok = post("/tokenize", {"content": src})["tokens"][:N]
def run(cache):
    r = post("/completion", {"prompt": tok, "n_predict": 200, "temperature": 0, "cache_prompt": cache}); t = r["timings"]
    print("  prompt %d tokens at %.0f t/s, %d tokens at %.1f t/s, drafts %s of %s" % (t["prompt_n"], t["prompt_per_second"], t["predicted_n"], t["predicted_per_second"], t.get("draft_n_accepted"), t.get("draft_n")), flush=True); return r["content"]
# the aborts come first: after one full run the server restores the prompt from its RAM cache and nothing can be aborted
n_abort = 0
for s in (8, 25, 45):
    try: post("/completion", {"prompt": tok, "n_predict": 200, "temperature": 0, "cache_prompt": True}, s); print("  not aborted")
    except Exception as e: n_abort += 1; print("  aborted after %d s" % s, type(e).__name__, flush=True)
    time.sleep(8)
b = run(True)
a = run(False)
n = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
print("  cancel test: %d of 3 aborted, texts" % n_abort, "equal" if a == b else "part at character %d of %d" % (n, len(a)))
