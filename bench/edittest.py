"""Edit a piece of code from the prompt: suffix drafts and head drafts alternate. usage: edittest.py <url> <tag> <file>"""
import hashlib, json, sys, urllib.request
U, tag = sys.argv[1], sys.argv[2]
L = open(sys.argv[3], errors="replace").read().split("\n")
T = [("rename", 400, "Rename every variable called `i` to `idx` and every `ret` to `result` in this code. Print the whole changed code, nothing else."),
     ("comments", 900, "Add a short comment above every if statement in this code. Print the whole code with the comments, nothing else."),
     ("copy", 1500, "Print this code again without any change, nothing else.")]
S = [0]*4
for r in (1, 2):
    for name, at, ask in T:
        b = {"messages": [{"role": "user", "content": "```\n" + "\n".join(L[at:at + 70]) + "\n```\n" + ask}], "max_tokens": 900, "temperature": 0, "cache_prompt": False,
             "chat_template_kwargs": {"enable_thinking": False}}
        d = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
        t = d["timings"]
        if r == 2:
            print(f"{tag} {name}: {t['predicted_n']} tok {t['predicted_per_second']:.2f} t/s, drafted {t.get('draft_n')} accepted {t.get('draft_n_accepted')}, text {hashlib.md5(d['choices'][0]['message']['content'].encode()).hexdigest()[:6]}", flush=True)
