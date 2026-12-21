#!/usr/bin/env python3
"""Prompt-reuse regression test for llama-server with MTP (deferred catch-up rows, decode graph cache).

usage: reuse_test.py <url> <out.json>
A "diverge" case: run a base request, then one whose prompt shares all but the last j generated tokens.
B "tail" case: run a base request, then extend its full text by 1..4 tokens (short prefill batches).
Every follow-up must return 200; the generated tokens are saved to compare variants of the same build.
"""
import json, sys, urllib.request, urllib.error
url, out = sys.argv[1], sys.argv[2]

def post(path, body):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode()[:200]}

def tok(s):
    return post("/tokenize", {"content": s})[1]["tokens"]

def gen(prompt, n):
    return post("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0, "cache_prompt": True,
                                "return_tokens": True, "ignore_eos": True})

base = tok("The history of the lighthouse begins in antiquity. Before the development of clearly defined ports, "
           "mariners were guided by fires built on hilltops. ")
alt = tok(" However, in the case of another example we see")
res, bad = [], 0
def rec(name, st, d):
    global bad
    t = d.get("timings", {})
    ok = st == 200
    bad += not ok
    res.append({"case": name, "status": st, "tokens": d.get("tokens"), "cache_n": t.get("cache_n"), "prompt_n": t.get("prompt_n")})
    print(name, st, "cache", t.get("cache_n"), "prompt", t.get("prompt_n"), "" if ok else d.get("error"), flush=True)

for n in (24, 25, 26, 27):
    for j in (1, 2, 3, 4):
        st, d = gen(base, n)
        g = d.get("tokens") or []
        if st != 200 or len(g) < n:
            rec(f"base n{n} j{j}", st, d); continue
        a = next(t for t in alt if t != g[n - j])
        rec(f"diverge n{n} j{j}", *gen(base + g[:n - j] + [a], 24))
for k in (1, 2, 3, 4):
    p = list(base)
    for turn in range(4):
        st, d = gen(p, 20)
        rec(f"tail k{k} turn{turn}", st, d)
        if st != 200:
            break
        p = p + d["tokens"] + alt[turn:turn + k]
json.dump(res, open(out, "w"))
print("FAILED", bad, "of", len(res))
