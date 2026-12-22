#!/usr/bin/env python3
"""Nondeterminism rate: fixed prompts round-robin from scratch; logs every off-mode result with time and GPU temperatures.
usage: det3_test.py <url> <tail.json> [rounds]"""
import json, sys, time, subprocess, urllib.request
url, ref = sys.argv[1], json.load(open(sys.argv[2])); rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 100
CASES = [("t3 k4 rep0", 30), ("t2 k4 rep1", 3), ("t2 k2 rep0", 0), ("t0 k3 rep0", 26), ("t1 k4 rep0", 7), ("t3 k2 rep0", 0)]
def ev(p):
    r = urllib.request.Request(url + "/completion", json.dumps({"prompt": p, "n_predict": 1, "temperature": 0, "n_probs": 5, "cache_prompt": False}).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=300))
    return tuple((t["id"], round(t["logprob"], 4)) for t in d["completion_probabilities"][0]["top_logprobs"])
def temps():
    return subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()
byk = {o["case"]: o for o in ref}; P = {c: byk[c]["prompt"] + byk[c]["tokens"][:i] for c, i in CASES}
got = {c: [] for c in P}; t0 = time.time(); T = []
for r in range(rounds):
    T.append(temps())
    for c in P: got[c].append((ev(P[c]), r, time.time() - t0))
bad = 0; modes = {}
for c, g in got.items():
    cnt = {}
    for x, _, _ in g: cnt[x] = cnt.get(x, 0) + 1
    m = max(cnt, key=cnt.get); modes[c] = m
    for x, r, t in g:
        if x != m:
            bad += 1; lp = dict(x).get(m[0][0])
            print(f"  off {c} round {r} t={t:.0f}s temps {T[r]} top1 {m[0][0]}->{x[0][0]} dlogprob {'n/a' if lp is None else round(lp - m[0][1], 4)}")
print(f"  OFF-MODE {bad} of {rounds*len(P)} temps first {T[0]} last {T[-1]} mode hash {hash(tuple(modes.values())) & 0xffffff:06x}", flush=True)
