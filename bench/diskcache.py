"""Chat switches with the disk prompt cache: diskcache.py <url> <state.json> first|again. Chat A is ~86k tokens, chat B ~28k (documents of tasks.py)."""
import json, random, sys, time, urllib.request, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import tasks
url, f, mode = sys.argv[1:4]
def ask(M, q):
    M.append({"role": "user", "content": q}); t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + '/v1/chat/completions', json.dumps({"messages": M, "temperature": 0, "max_tokens": 1500}).encode(), {'Content-Type': 'application/json'}), timeout=3600))
    m = r['choices'][0]['message']; tm = r['timings']; M.append({"role": "assistant", "content": m.get('content') or ''}); return time.time() - t, tm, m.get('content') or ''
def show(name, r, want): print(f"{name:34s} total {r[0]:6.1f} s, until the first token {r[0] - r[1]['predicted_ms'] / 1000:6.1f} s, prompt read {r[1]['prompt_n']:6d}, from the cache {r[1].get('cache_n', 0):6d}, {r[1]['predicted_per_second']:.1f} t/s, answer {'right' if tasks.grade_final(r[2], want) else 'WRONG: ' + r[2][-80:]!r}", flush=True)
def chat(seed, words):
    doc, qs = tasks.long_doc(random.Random(seed), words); return ["Read this document.\n\n" + doc + "\n\nUse only the document. " + qs[0][0] + tasks.FIN] + [q + tasks.FIN for q, _ in qs[1:]], [str(a) for _, a in qs]
A, a = chat(3, 71000); B, b = chat(1, 23500)
if mode == 'first':
    MA, MB = [], []
    show('A, 1st question', ask(MA, A[0]), a[0]); show('A, 2nd', ask(MA, A[1]), a[1]); show('B, 1st question', ask(MB, B[0]), b[0]); show('back to A, 3rd', ask(MA, A[2]), a[2]); show('back to B, 2nd', ask(MB, B[1]), b[1]); json.dump([MA, MB], open(f, 'w'))
else:
    MA, MB = json.load(open(f)); show('after the restart, A, 4th', ask(MA, A[3]), a[3]); show('after the restart, B, 3rd', ask(MB, B[2]), b[2])
    json.dump([MA, MB], open(f, 'w'))
