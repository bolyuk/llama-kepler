"""Requests of several kinds for the suffix drafter: samload.py <url> <tag> <llama.cpp dir>. Prints speed, drafts and the md5 of every answer"""
import hashlib, json, sys, urllib.request
U, tag, D = sys.argv[1:4]
L = open(D + "/src/llama-context.cpp", errors="replace").read().split("\n"); code = lambda a, n: "```\n" + "\n".join(L[a:a + n]) + "\n```\n"
big = "\n".join(L[:2300])
rows = "\n".join("%d;%s;%s;%.2f" % (1000 + i*7, ["Anna", "Boris", "Clara", "Dmitri", "Eva"][i % 5], ["Kiel", "Bonn", "Ulm"][i*i % 3], (i*37 % 500)/3) for i in range(40))
T = [("rename", 0, 900, code(400, 70) + "Rename every variable called `i` to `idx` and every `ret` to `result` in this code. Print the whole changed code, nothing else."),
     ("comments", 0, 900, code(900, 70) + "Add a short comment above every if statement in this code. Print the whole code with the comments, nothing else."),
     ("refactor", 1, 1200, code(1300, 60) + "Find problems in this code, then show a corrected version."),
     ("json", 0, 1000, rows + "\nConvert these rows (id;name;city;amount) to a JSON array of objects."),
     ("explain", 1, 900, code(600, 80) + "Explain step by step what this code does and quote the important lines."),
     ("prose", 1, 900, "Tell a short story about a lighthouse keeper who discovers a message in a bottle."),
     ("russian", 1, 900, "Объясни подробно, как работает протокол TCP: установка соединения, управление потоком и контроль перегрузки."),
     ("python", 1, 1200, "Write a Python function that parses an INI file into a nested dict, with error handling and unit tests."),
     ("long-explain", 1, 900, "```\n" + big + "\n```\nWhich functions in this file touch the memory module, and what does each of them do?"),
     ("long-edit", 0, 900, "```\n" + big + "\n```\nPrint the constructor of llama_context from this file again, with every log line removed."),
     ("long-prose", 1, 700, "```\n" + big + "\n```\nForget the code. Describe in a few paragraphs how bread is baked.")]
sm = sn = 0
for name, think, n, q in T:
    b = {"messages": [{"role": "user", "content": q}], "max_tokens": n, "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": bool(think)}}
    d = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
    t = d["timings"]; m = d["choices"][0]["message"]; sm += t["predicted_ms"]; sn += t["predicted_n"]
    print("  %s %-12s prompt %5d, %4d tok %6.2f t/s, drafted %4s accepted %4s, text %s" % (tag, name, t["prompt_n"], t["predicted_n"], t["predicted_per_second"], t.get("draft_n"), t.get("draft_n_accepted"),
          hashlib.md5(((m.get("reasoning_content") or "") + (m.get("content") or "")).encode()).hexdigest()[:6]), flush=True)
print("%s TOTAL %.2f t/s" % (tag, 1000*sn/sm), flush=True)
