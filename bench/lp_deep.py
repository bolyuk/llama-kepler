#!/usr/bin/env python3
"""Greedy tokens with their top-5 log probabilities for 4 prompts of ~9k tokens (sparse QSA attention) -> json (compare with lp_cmp.py). usage: lp_test.py <url> <tag>"""
import json, sys, urllib.request, re
url, tag = sys.argv[1], sys.argv[2]
import glob
src = [open(f, errors="replace").read() for f in sorted(glob.glob("/opt/llm/llama.cpp-master/src/llama-*.cpp"), key=lambda f: -len(open(f, errors="replace").read()))[:4]]
P = [t[:34000] + "\n\nExplain what this code does and name its most important functions." for t in src]
out = []
for p in P:
    b = {"messages": [{"role": "user", "content": p}], "max_tokens": 160, "temperature": 0, "cache_prompt": False, "logprobs": True, "top_logprobs": 5}
    d = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
    out.append([[t["token"], [[x["token"], x["logprob"]] for x in t["top_logprobs"]]] for t in d["choices"][0]["logprobs"]["content"]])
json.dump(out, open(f"/opt/llm/tmp/reuse/lp-{tag}.json", "w")); print(tag, "saved", [len(o) for o in out])
