#!/usr/bin/env python3
"""Like head_test.py with 24 prompts (8 Russian) x 400 tokens, for changes that alter the texts: the draft acceptance of
6 prompts moves by +-2 points when only the rounding changes. usage: head_test2.py <url> <tag>"""
import json, sys, hashlib, urllib.request
url, tag = sys.argv[1], sys.argv[2]
P = ["Write a detailed explanation of how a hash table works, including collision resolution strategies and their trade-offs.",
     "Write a Python function that parses an INI file into a nested dict, with error handling and unit tests.",
     "Tell a short story about a lighthouse keeper who discovers a message in a bottle.",
     "Объясни подробно, как работает протокол TCP: установка соединения, управление потоком и контроль перегрузки.",
     "Write a bash script that backs up a directory to a remote server with rsync, rotates old backups and logs errors.",
     "Напиши короткий рассказ о смотрителе маяка, который нашёл письмо в бутылке.",
     "Explain how a four-stroke engine works, step by step.",
     "Compare PostgreSQL and SQLite for a small web application.",
     "Write a Kotlin data class for a calendar event and a function that finds overlapping events in a list.",
     "Какие есть способы охлаждать серверные видеокарты в обычном корпусе? Сравни их.",
     "Summarize the causes of the First World War.",
     "Write a SQL query that returns the top three products per category by revenue and explain it.",
     "Объясни, чем отличается Docker от виртуальной машины.",
     "Give me a weekly workout plan for a beginner with three gym days.",
     "Write a C function that reverses a singly linked list, iteratively and recursively.",
     "Как приготовить борщ? Напиши подробный рецепт.",
     "Explain the difference between supervised, unsupervised and reinforcement learning with examples.",
     "Write a polite email asking a landlord to repair a broken heater.",
     "Напиши на Python скрипт, который ищет дубликаты файлов в папке по хешу.",
     "Describe the water cycle for a ten year old child.",
     "What are the pros and cons of ZFS compared with ext4 on a home server?",
     "Составь план поездки в Берлин на три дня.",
     "Write a regular expression that validates an IPv4 address and explain every part of it.",
     "Расскажи, как работает двухфакторная аутентификация и какие у неё слабые места."]
def ask(p, n):
    b = {"messages": [{"role": "user", "content": p}], "max_tokens": n, "temperature": 0, "cache_prompt": False}
    q = urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(q, timeout=300))
for p in P[:6]:
    ask(p, 128) # warm-up: graph captures
S = []
for n, p in enumerate(P, 1):
    d = ask(p, 400); t = d["timings"]; m = d["choices"][0]["message"]
    h = hashlib.md5(((m.get("reasoning_content") or "") + (m.get("content") or "")).encode()).hexdigest()[:8]
    dn, da, N = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0, t["predicted_n"]
    S.append((t["predicted_ms"], N, dn, da))
    print(f"  {tag} p{n} {h} {t['predicted_per_second']:.2f} t/s draft {dn} acc {da} tok/round {N/(N-da):.2f} ms/round {t['predicted_ms']/(N-da):.2f}", flush=True)
ms, N, dn, da = map(sum, zip(*S))
print(f"{tag} TOTAL {1000*N/ms:.2f} t/s acc {100*da/max(dn,1):.1f} % drafted/round {dn/(N-da):.2f} tok/round {N/(N-da):.3f} ms/round {ms/(N-da):.2f}", flush=True)
