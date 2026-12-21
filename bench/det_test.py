#!/usr/bin/env python3
"""Determinism: the same prompt evaluated from scratch must give the same top logprobs.
usage: det_test.py <url> [reps]"""
import json, sys, urllib.request
url = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 8
def post(path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))
TXT = ("The main causes of the French Revolution were the financial crisis of the monarchy, social inequality and the spread of "
       "Enlightenment ideas among the educated classes. The state was close to bankruptcy after several wars, bread prices rose "
       "sharply after poor harvests, and the tax burden fell mostly on the third estate, while the nobility and the clergy kept "
       "their privileges. In 1789 the king summoned the Estates General for the first time since 1614. ") * 8
toks = post("/tokenize", {"content": TXT})["tokens"]
other = post("/tokenize", {"content": "def parse_ini(path):\n    result = {}\n    with open(path) as f:\n        for line in f:\n            line = line.strip()\n"})["tokens"]
def ev(p):
    d = post("/completion", {"prompt": p, "n_predict": 1, "temperature": 0, "n_probs": 5, "cache_prompt": False})
    return tuple((t["id"], round(t["logprob"], 4)) for t in d["completion_probabilities"][0]["top_logprobs"])
for n in (2, 4, 5, 8, 16, 31, 32, 33, 48, 64, 128, 512):
    for name, inter in (("same", False), ("interleaved", True)):
        got = []
        for _ in range(reps):
            if inter: ev(other)
            got.append(ev(toks[:n]))
        d = {}
        for g in got: d[g] = d.get(g, 0) + 1
        lp = [dict(g).get(got[0][0][0]) for g in got]; lp = [x for x in lp if x is not None]
        print(f"n {n:4d} {name:12s} distinct {len(d)}/{reps} top1 ids {sorted({g[0][0] for g in got})} logprob spread {max(lp)-min(lp):.4f}", flush=True)
