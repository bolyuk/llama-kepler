#!/usr/bin/env python3
"""PLE residency check: fixed prompts against a running llama-server, with major faults and disk reads per request.
usage: ple_ram.py <url> <pid> <block device>"""
import json, sys, time, hashlib, urllib.request
url, pid, dev = sys.argv[1], sys.argv[2], sys.argv[3]
P = ["Write a detailed explanation of how a hash table works, including collision resolution strategies and their trade-offs.",
     "Напиши подробное объяснение того, как работает хеш-таблица, включая стратегии разрешения коллизий и их компромиссы.",
     "Write a Python function that parses an ISO 8601 date string without using datetime, with tests."]
def snap():
    maj = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[9])
    rd = next(int(l.split()[5]) for l in open("/proc/diskstats") if l.split()[2] == dev) * 512 / 2**20
    return maj, rd
def mem():
    st = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open(f"/proc/{pid}/status") if l.startswith(("VmRSS", "RssAnon", "RssFile", "VmSwap"))}
    mi = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith(("MemAvailable", "MemFree", "SwapFree"))}
    return {**st, **mi}
print("mem MiB", mem(), flush=True)
for r in (1, 2, 3):
    for n, p in enumerate(P, 1):
        a = snap()
        body = {"messages": [{"role": "user", "content": p}], "max_tokens": 256, "temperature": 0, "cache_prompt": False}
        q = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(q, timeout=300)); b = snap()
        t = d["timings"]; m = d["choices"][0]["message"]
        h = hashlib.md5(((m.get("reasoning_content") or "") + (m.get("content") or "")).encode()).hexdigest()[:8]
        print(f"r{r} p{n} {h} tg {t['predicted_per_second']:.2f} pp {t['prompt_per_second']:.1f} draft {t.get('draft_n')} acc {t.get('draft_n_accepted')}"
              f" majflt {b[0]-a[0]} read {b[1]-a[1]:.1f} MiB", flush=True)
print("mem MiB", mem(), flush=True)
