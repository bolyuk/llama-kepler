"""Speed and draft acceptance per kind of text on a running llama-server: 6 code, 3 English, 3 Russian prompts, 512 tokens, T = 0; round 2 counts.
GT_THINK=1 thinking on, GT_TEMP=0.7 temperature (both rounds count, each prompt with its own fixed seed), GT_TOOLS=1 offers a tool (lazy grammar)
usage: grouptest.py <url> <tag>"""
import hashlib, json, os, sys, urllib.request
E = os.environ
U, tag = sys.argv[1], sys.argv[2]
G = {"code": ["Write a Python class for an LRU cache with get, put and a max size, plus unit tests. Only code.",
              "Write a C function that parses a CSV line with quoted fields into an array of strings, with error handling. Only code.",
              "Write a Kotlin Ktor server with GET, POST and DELETE routes for a todo list kept in memory. Only code.",
              "Write a Python script that reads a log file and prints the ten most frequent IP addresses with counts. Only code.",
              "Write a JavaScript function that debounces another function, with an immediate option, and three usage examples. Only code.",
              "Write a SQL schema for a library with books, authors, members and loans, and five typical queries. Only code."],
     "en": ["Explain how a hash table works, including collision resolution and its trade-offs.",
            "Tell a short story about a lighthouse keeper who discovers a message in a bottle.",
            "Compare trains and planes for a trip of 800 km. Consider time, price and comfort."],
     "ru": ["Объясни подробно, как работает протокол TCP: установка соединения, управление потоком и контроль перегрузки.",
            "Напиши короткий рассказ о смотрителе маяка, который нашёл письмо в бутылке.",
            "Чем отличаются дизельный и бензиновый двигатели? Объясни простыми словами."]}
S = {g: [] for g in G}
for r in (1, 2):
    for g, P in G.items():
        for p in P:
            b = {"messages": [{"role": "user", "content": p}], "max_tokens": 512, "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": E.get("GT_THINK") == "1"}}
            if "GT_TEMP" in E:
                b |= {"temperature": float(E["GT_TEMP"]), "top_p": 0.95, "seed": 1000*r + P.index(p)}
            if E.get("GT_TOOLS") == "1":
                b["tools"] = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city",
                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
            d = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
            t = d["timings"]; m = d["choices"][0]["message"]
            if r == 2 or "GT_TEMP" in E:
                S[g].append((t["predicted_ms"], t["predicted_n"], t.get("draft_n") or 0, t.get("draft_n_accepted") or 0,
                             hashlib.md5(((m.get("reasoning_content") or "") + (m.get("content") or "")).encode()).hexdigest()[:4]))
for g, L in S.items():
    ms, n, dn, da = [sum(x[i] for x in L) for i in range(4)]
    print(f"{tag} {g}: {1000*n/ms:.2f} t/s, acc {100*da/max(dn,1):.1f} %, drafted/round {dn/(n-da):.2f}, tok/round {n/(n-da):.3f}, ms/round {ms/(n-da):.1f}, per prompt {' '.join('%.1f' % (1000*x[1]/x[0]) for x in L)}, texts {' '.join(x[4] for x in L)}", flush=True)
