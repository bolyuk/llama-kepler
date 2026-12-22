#!/usr/bin/env python3
"""Nondeterminism with speculation on: greedy generations from fixed prompts, repeated round-robin from scratch.
Compares tokens, draft/accept counts and (when the server returns them) logprobs with the most common result.
usage: mtpdet_test.py <url> <tail.json> [rounds] [n_predict]"""
import json, sys, urllib.request
from collections import Counter
url, ref = sys.argv[1], json.load(open(sys.argv[2]))
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 40
npred = int(sys.argv[4]) if len(sys.argv) > 4 else 64
CASES = [("t3 k4 rep0", 30), ("t2 k4 rep1", 3), ("t2 k2 rep0", 0), ("t0 k3 rep0", 26), ("t1 k4 rep0", 7), ("t3 k2 rep0", 0)]
def gen(p):
    b = {"prompt": p, "n_predict": npred, "temperature": 0, "n_probs": 1, "cache_prompt": False, "return_tokens": True, "ignore_eos": True}
    r = urllib.request.Request(url + "/completion", json.dumps(b).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=300)); t = d["timings"]
    lp = tuple(round(x["logprob"], 4) for x in d.get("completion_probabilities", []))
    return tuple(d["tokens"]), lp, (t.get("draft_n"), t.get("draft_n_accepted"))
byk = {o["case"]: o for o in ref}; P = {c: byk[c]["prompt"] + byk[c]["tokens"][:i] for c, i in CASES}
got = {c: [] for c in P}
for r in range(rounds):
    for c in P: got[c].append(gen(P[c]))
bt = bl = bd = 0
for c, g in got.items():
    m = Counter(g).most_common(1)[0][0]
    for r, x in enumerate(g):
        if x == m: continue
        td = next((i for i, (a, b) in enumerate(zip(x[0], m[0])) if a != b), None)
        n = td if td is not None else npred
        ld = [(i, abs(a - b)) for i, (a, b) in enumerate(zip(x[1][:n], m[1][:n])) if a != b]
        bt += td is not None; bl += bool(ld); bd += x[2] != m[2]
        print(f"  off {c} round {r} first token diff {td} logprob diffs {len(ld)} first {ld[0][0] if ld else None} max {max((d for _, d in ld), default=0):.4f} draft {x[2]} vs {m[2]}")
    print(f"  {c}: {len(set(g))} distinct results, {len(m[1])} logprobs, draft {m[2]}, tokens hash {hash(m[0]) & 0xffffff:06x}")
print(f"  TOTAL {rounds*len(P)} requests: tokens differ {bt}, logprobs differ {bl}, draft counts differ {bd}", flush=True)
