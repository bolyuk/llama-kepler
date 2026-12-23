#!/usr/bin/env python3
"""Rollback / restore test on a running llama-server (one slot, prompt cache on): turns, an edited last message (context checkpoint),
switching between two conversations (prompt cache save / restore), short edits near the end. Prints one hash per request; compare two builds.
usage: state_test.py <url> <tag> [n_ctx tokens of filler]"""
import json, sys, hashlib, urllib.request, os
url, tag = sys.argv[1], sys.argv[2]; fill = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request(url + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1500))
src = open("/opt/llm/llama.cpp-master/src/llama-graph.cpp").read()
def text(off, n):
    t = post("/tokenize", {"content": src[off:off + n*6]})["tokens"][:n]; return post("/detokenize", {"tokens": t})["content"]
H = []
def ask(name, msgs, n=96):
    d = post("/v1/chat/completions", {"messages": msgs, "max_tokens": n, "temperature": 0, "cache_prompt": True})
    m = d["choices"][0]["message"]; t = d["timings"]; a = (m.get("reasoning_content") or "") + "|" + (m.get("content") or "")
    h = hashlib.md5(a.encode()).hexdigest()[:8]; H.append(h)
    print(f"  {tag} {name:28s} {h} cached {t.get('cache_n')} prompt {t['prompt_n']} in {t['prompt_ms']:.0f} ms, gen {t['predicted_per_second']:.1f} t/s, acc {t.get('draft_n_accepted')}/{t.get('draft_n')}", flush=True)
    return {"role": "assistant", "content": m.get("content") or "ok."}
U = lambda s: {"role": "user", "content": s}
A = [U("Here is some code:\n" + text(0, fill) + "\nWhat does it do? Answer briefly.")]
A.append(ask("A1", A)); A.append(U("Name three functions in it."))
r = ask("A2", A)
for i, s in enumerate(["Name four functions in it.", "Name five structs in it, sorted.", "Which headers does it include?"]):
    ask(f"A2 edited {i}", A[:-1] + [U(s)])
B = [U("Другой код:\n" + text(60000, fill//2) + "\nОбъясни кратко.")]
B.append(ask("B1", B)); B.append(U("Есть ли в нём ошибки?")); ask("B2", B)
A += [r, U("Which of them is the longest?")]; ask("back to A3", A)
B += [U("А теперь на английском.")]; ask("back to B3", B[:2] + B[3:])
for k in range(5): ask(f"A3 tail edit {k}", A[:-1] + [U("Which of them is the longest?" + " Please"*k)], 48)
print(tag, "ALL", hashlib.md5("".join(H).encode()).hexdigest()[:8])
