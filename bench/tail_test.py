#!/usr/bin/env python3
"""Short prompt tails (1..4 new tokens) after a cached prefix, identical prompts for every variant.
usage: tail_test.py gen <url> <out.json> | cmp <url> <ref.json> <other.json>...
cmp: first differing token per case, with the top-2 logprob gap at that position (asked from the running server)."""
import json, sys, urllib.request
def post(url, path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))
def gen(url, p, n, **kw):
    return post(url, "/completion", {"prompt": p, "n_predict": n, "temperature": 0, "cache_prompt": True, "return_tokens": True, "ignore_eos": True, **kw})
TXT = ["The history of the lighthouse begins in antiquity. Before the development of clearly defined ports, mariners were guided by fires built on hilltops.",
       "def parse_ini(path):\n    \"\"\"Parse an INI file into a nested dict.\"\"\"\n    result = {}\n    section = None\n    with open(path) as f:\n        for line in f:\n",
       "Протокол TCP обеспечивает надёжную доставку данных. Соединение устанавливается с помощью трёхстороннего рукопожатия, после чего стороны обмениваются сегментами.",
       "The main causes of the French Revolution were the financial crisis of the monarchy, social inequality and the spread of Enlightenment ideas among the"]
mode, url = sys.argv[1], sys.argv[2]
if mode == "gen":
    out = []
    ext = post(url, "/tokenize", {"content": " and then the other one was also seen in a different place"})["tokens"]
    for ti, t in enumerate(TXT):
        base = post(url, "/tokenize", {"content": t})["tokens"]
        for k in (1, 2, 3, 4):
            for rep in (0, 1):
                a = gen(url, base, 1)               # 1 token: the KV then holds exactly the base prompt
                p = base + a["tokens"] + ext[ti:ti + k - 1]
                d = gen(url, p, 48)
                out.append({"case": f"t{ti} k{k} rep{rep}", "prompt": p, "tokens": d["tokens"], "prompt_n": d["timings"]["prompt_n"]})
    json.dump(out, open(sys.argv[3], "w"))
    byk = {o["case"]: o for o in out}
    print("cases", len(out), "prompt_n", sorted({o["prompt_n"] for o in out}),
          "rep0 != rep1:", [c for c in byk if c.endswith("rep0") and byk[c]["tokens"] != byk[c[:-1] + "1"]["tokens"]])
else:
    ref = {o["case"]: o for o in json.load(open(sys.argv[3]))}
    for f in sys.argv[4:]:
        n = 0
        for o in json.load(open(f)):
            r = ref[o["case"]]
            if r["prompt"] != o["prompt"]:
                print(f, o["case"], "PROMPT DIFFERS"); n += 1; continue
            i = next((i for i, (x, y) in enumerate(zip(r["tokens"], o["tokens"])) if x != y), None)
            if i is None: continue
            n += 1
            q = gen(url, r["prompt"] + r["tokens"][:i], 1, n_probs=3, cache_prompt=False)
            top = q["completion_probabilities"][0]["top_logprobs"]
            print(f, o["case"], "first diff", i, "ref", r["tokens"][i], "got", o["tokens"][i], "top", [(t["id"], round(t["logprob"], 3)) for t in top])
        print(f, "different:", n, "of", len(ref))
