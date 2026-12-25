# fixed part of a short chat turn (A28): the same conversation, turns of 5..600 new tokens, each marked in the trace file by its time
import json, sys, time, urllib.request
U = sys.argv[1]
def post(p, d): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=900))
W = "the keeper of the old lighthouse walked down to the harbour and counted boats while rain fell over stones and nets".split()
def text(n, s): return " ".join(W[(i*7 + i//11 + s) % len(W)] for i in range(n))
m = [{"role": "user", "content": text(int(sys.argv[2]) if len(sys.argv) > 2 else 3000, 0) + "\nSay ok."}]
for k, n in enumerate([0, 1, 1, 20, 20, 60, 60, 150, 150, 230, 230, 400, 400]):
    if k: m.append({"role": "user", "content": text(n, k) + " Say ok."})
    t0 = time.monotonic(); r = post('/v1/chat/completions', {"messages": m, "max_tokens": 40, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}); t1 = time.monotonic()
    x = r['choices'][0]['message']; tm = r['timings']
    print("turn %2d words %3d: cached %d processed %d prompt %.0f ms, generated %d in %.0f ms, whole request %.0f ms, sent at %.1f" % (k, n, tm['cache_n'], tm['prompt_n'], tm['prompt_ms'], tm['predicted_n'], tm['predicted_ms'], (t1 - t0) * 1000, t0 * 1000), flush=True)
    m.append({"role": "assistant", "content": x.get('content') or 'ok'})
