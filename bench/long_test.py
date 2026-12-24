#!/usr/bin/env python3
"""MTP head / draft length A/B on a running llama-server: 6 fixed prompts (1 Russian), 2 rounds, 256 tokens; round 2 counts.
usage: head_test.py <url> <tag>"""
import json, sys, hashlib, urllib.request
url, tag, NT = sys.argv[1], sys.argv[2], int(sys.argv[3])
P = ["Write a detailed explanation of how a hash table works, including collision resolution strategies and their trade-offs.",
     "Write a Python function that parses an INI file into a nested dict, with error handling and unit tests.",
     "Tell a short story about a lighthouse keeper who discovers a message in a bottle.",
     "Объясни подробно, как работает протокол TCP: установка соединения, управление потоком и контроль перегрузки.",
     "Write a bash script that backs up a directory to a remote server with rsync, rotates old backups and logs errors.",
     "Напиши короткий рассказ о смотрителе маяка, который нашёл письмо в бутылке."]
S = []
for r in (2,):
    for n, p in enumerate(P[:int(sys.argv[4]) if len(sys.argv) > 4 else None], 1):
        b = {"messages": [{"role": "user", "content": p}], "max_tokens": NT, "temperature": 0, "cache_prompt": False}
        q = urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(q, timeout=300)); t = d["timings"]; m = d["choices"][0]["message"]
        h = hashlib.md5(((m.get("reasoning_content") or "") + (m.get("content") or "")).encode()).hexdigest()[:8]
        dn, da, N = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0, t["predicted_n"]
        if r == 2:
            rounds = N - da; S.append((t["predicted_ms"], N, dn, da))
            print(f"  {tag} p{n} {h} {t['predicted_per_second']:.2f} t/s draft {dn} acc {da} ({100*da/max(dn,1):.0f} %) tok/round {N/rounds:.2f} ms/round {t['predicted_ms']/rounds:.1f}", flush=True)
ms, N, dn, da = map(sum, zip(*S))
print(f"{tag} TOTAL {1000*N/ms:.2f} t/s acc {100*da/max(dn,1):.1f} % drafted/round {dn/(N-da):.2f} tok/round {N/(N-da):.2f} ms/round {ms/(N-da):.1f}", flush=True)
