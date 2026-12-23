"""Draft acceptance after a long prompt: 3 documents (code, English, Russian), 3 questions each on the cached document.
usage: wintest.py <url> <tag> ; env WT_TOK = document tokens (default 24000)"""
import hashlib, json, os, sys, urllib.request
U, tag = sys.argv[1], sys.argv[2]
N = int(os.environ.get("WT_TOK", "24000"))
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1500))
K = "/opt/llm/tmp/kld/"
D = [("code", K + "code-py-cpp.txt", ["Explain what the first half of this code does.", "Write a unit test for one function of this code.", "List possible bugs in the last part of this code."]),
     ("en", K + "wikitext-2-raw-test.txt", ["Summarise the last article above.", "Which people are mentioned in the text? Describe three of them.", "Write a quiz with five questions about the text."]),
     ("ru", K + "ru-wikipedia.txt", ["Кратко перескажи последнюю статью.", "Какие люди упоминаются в тексте? Опиши троих.", "Составь пять вопросов по тексту с ответами."])]
A = []
for name, f, qs in D:
    toks = post("/tokenize", {"content": open(f, errors="replace").read()[:N*6]})["tokens"][:N]
    doc = post("/detokenize", {"tokens": toks})["content"]
    S = []; pp = None
    for q in qs:
        d = post("/v1/chat/completions", {"messages": [{"role": "user", "content": doc + "\n\n" + q}], "max_tokens": 320, "temperature": 0})
        t = d["timings"]; m = d["choices"][0]["message"]
        pp = pp or (t["prompt_n"], t["prompt_ms"]/1000, t["prompt_per_second"])
        S.append((t["predicted_ms"], t["predicted_n"], t.get("draft_n") or 0, t.get("draft_n_accepted") or 0,
                  hashlib.md5(((m.get("reasoning_content") or "") + (m.get("content") or "")).encode()).hexdigest()[:6], t["prompt_n"]))
    ms, n, dn, da = [sum(s[i] for s in S) for i in range(4)]; A.append((ms, n, dn, da, pp[1]))
    print(f"  {tag} {name}: prompt {pp[0]} tok {pp[1]:.1f} s {pp[2]:.1f} t/s | gen {1000*n/ms:.2f} t/s, acc {da}/{dn} = {100*da/max(dn,1):.1f} %, texts {' '.join(s[4] for s in S)}, later prompts {S[1][5]} {S[2][5]}", flush=True)
ms, n, dn, da, p = map(sum, zip(*A))
print(f"{tag} TOTAL prompts {p:.1f} s, gen {1000*n/ms:.2f} t/s, acc {100*da/max(dn,1):.1f} %, tok/round {n/(n-da):.3f}", flush=True)
