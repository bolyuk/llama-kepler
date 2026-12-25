# A26: requests that need the whole logits row (logprobs, top_k 0) against normal ones. Hash of texts and of the reported probabilities
import hashlib, json, sys, urllib.request
U = sys.argv[1]
def post(p, d): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=900))
P = "Write a short story about a lighthouse keeper who finds a letter in a bottle.\n"
h = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
for name, o in [("normal", dict(temperature=0)), ("logprobs 200", dict(temperature=0, n_probs=200)), ("logprobs 5000", dict(temperature=0, n_probs=5000, n_predict=40)),
                ("top_k 0, temp 1", dict(temperature=1, seed=7, top_k=0, top_p=1, min_p=0)), ("top_k 0, temp 1.5", dict(temperature=1.5, seed=9, top_k=0, top_p=1, min_p=0)),
                ("normal", dict(temperature=0)), ("top_k 40, temp 1", dict(temperature=1, seed=7))]:
    r = post('/completion', {**dict(prompt=P, n_predict=300, cache_prompt=False), **o}); t = r['timings']
    pr = r.get('completion_probabilities') or []
    v = " ".join("%d:%.4f" % (x['id'], x['logprob']) for tok in pr for x in tok.get('top_logprobs', []))
    tail = pr[5]['top_logprobs'][-1]['logprob'] if pr else 0
    print("  %-18s %3d tokens %6.2f t/s  text %s  probs %s (%d) last %.4f" % (name, t['predicted_n'], t['predicted_per_second'], h(r['content']), h(v), len(pr), tail), flush=True)
