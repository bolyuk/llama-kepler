#!/usr/bin/env python3
"""Cut the KLD texts to exact token counts with a running llama-server (any GGUF with the same vocab).
usage: kld_prep.py <url> <dir>  -> mix2k.txt (2 chunks of 2048 per text: en, ru, code) and deep-ru.txt (10240 tokens + slack)"""
import json, sys, urllib.request
url, d = sys.argv[1], sys.argv[2]
def post(p, b):
    r = urllib.request.Request(url + p, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))
tok = lambda s: post("/tokenize", {"content": s})["tokens"]
det = lambda t: post("/detokenize", {"tokens": t})["content"]
def cut(name, n, skip=2000):
    s = open(f"{d}/{name}", encoding="utf-8").read()
    s = s[s.index("\n", skip) + 1:]
    return det(tok(s[:n * 8])[:n]).replace("�", "")
mix = "".join(cut(f, 4096) for f in ("wikitext-2-raw-test.txt", "ru-wikipedia.txt", "code-py-cpp.txt"))
mix += cut("wikitext-2-raw-test.txt", 600, 100000)   # slack: perplexity drops an incomplete last chunk
open(f"{d}/mix2k.txt", "w").write(mix)
deep = cut("ru-wikipedia.txt", 21000, 60000)
open(f"{d}/deep-ru.txt", "w").write(deep)
print("mix tokens", len(tok(mix)), "deep tokens", len(tok(deep)))
