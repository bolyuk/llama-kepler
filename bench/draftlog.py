"""Rounds of the draft head per kind of text, for bench/draftsim.py. The server runs with bench/draftlog.diff and KG_MTP_ADAPT=0 (always two drafts).
usage: draftlog.py <url> <server log> <out>   out: one line per round, "group prompt drafted accepted p1 p2 us" """
import json, sys, time, urllib.request
U, LOG, OUT = sys.argv[1:4]
src = open("/opt/llm/llama.cpp-master/src/llama-grammar.cpp").read()[:9000]
G = {
 "code": ["Write a Python class for an LRU cache with get, put and a max size, plus unit tests. Only code.",
          "Write a Kotlin Ktor server with GET, POST and DELETE routes for a todo list kept in memory. Only code.",
          "Write a Rust program that walks a directory tree and prints the ten largest files. Only code.",
          "Write a bash script that makes a dated backup of a folder, keeps the last 7 copies and logs errors. Only code.",
          "Write a Go function that limits the number of requests per user with a token bucket, plus a test. Only code."],
 "mixed": ["Explain step by step how to set up a reverse proxy with nginx and TLS, with all configuration files.",
           "What is wrong with this code and how would you improve it?\n\n" + src[:5000],
           "Как устроен цикл событий в JavaScript? Объясни с примерами кода.",
           "Give me a table of the ten most used Linux file systems with maximum size, year and main use, then a short recommendation."],
 "json": ["Produce a JSON array with 15 fictional employees: id, name, department, salary, skills (list), address (object). Only JSON.",
          "Write an OpenAPI 3 specification in YAML for a small library service with books and loans. Only YAML."],
 "prose": ["Explain how a hash table works, including collision resolution and its trade-offs.",
           "Tell a short story about a lighthouse keeper who discovers a message in a bottle.",
           "Compare trains and planes for a trip of 800 km. Consider time, price and comfort.",
           "Напиши короткий рассказ о смотрителе маяка, который нашёл письмо в бутылке.",
           "Чем отличаются дизельный и бензиновый двигатели? Объясни простыми словами.",
           "Расскажи о причинах падения Западной Римской империи.",
           "Schreibe eine Zusammenfassung der Geschichte Berlins im 20. Jahrhundert."],
 "math": ["A train leaves at 9:40 at 72 km/h, another at 10:05 from the same station at 96 km/h. When and where does the second one catch up? Show the steps.",
          "Prove that the square root of 3 is irrational, then solve x^2 - 5x + 3 = 0."]}
f = open(OUT, "w")
S = {}
for think in (False, True):
    for g, P in G.items():
        for i, p in enumerate(P):
            pos = open(LOG, "rb").seek(0, 2)
            b = {"messages": [{"role": "user", "content": p}], "max_tokens": 700, "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": think}}
            d = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
            time.sleep(0.3); h = open(LOG, "rb"); h.seek(pos)
            L = [l.split() for l in h.read().decode(errors="replace").splitlines() if l.startswith("MTPR ")]
            for l in L[1:]:
                f.write("%s%s %d %s\n" % (g, "-think" if think else "", i, " ".join(l[1:])))
            t = d["timings"]; S.setdefault(g + ("-think" if think else ""), []).append((t["predicted_n"], t["predicted_ms"], t.get("draft_n") or 0, t.get("draft_n_accepted") or 0))
for g, L in S.items():
    n, ms, dn, da = [sum(x[k] for x in L) for k in range(4)]
    print("%-13s %6.2f t/s, %.2f ms per round, %.2f drafted, %.3f tokens per round" % (g, 1000*n/ms, ms/(n - da), dn/(n - da), n/(n - da)))
