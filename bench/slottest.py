#!/usr/bin/env python3
"""Slot save / restore across a server restart. usage: slottest.py <url> save|load <n tokens>
save: long prompt, answer, save the slot, second turn (reference). load: restore the slot, the same second turn, compare."""
import json, sys, time, hashlib, glob, urllib.request
U, mode, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); ref = f"/tmp/slottest-{n}.json"
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1500))
def ask(name, msgs, k):
    t = time.time(); d = post("/v1/chat/completions", {"messages": msgs, "max_tokens": k, "temperature": 0, "cache_prompt": True, "logprobs": True, "top_logprobs": 3})
    c = d["choices"][0]; m = c["message"]; tm = d["timings"]
    h = hashlib.md5(((m.get("reasoning_content") or "") + "|" + (m.get("content") or "")).encode()).hexdigest()[:8]
    lp = hashlib.md5(json.dumps([[x["logprob"], [y["logprob"] for y in x["top_logprobs"]]] for x in c["logprobs"]["content"]]).encode()).hexdigest()[:8]
    print(f"{name:14s} text {h} logprobs {lp} cached {tm.get('cache_n')} prompt {tm['prompt_n']} in {tm['prompt_ms']/1000:.1f} s, {tm['predicted_per_second']:.1f} t/s, wall {time.time()-t:.1f} s", flush=True)
    return m.get("content") or "ok.", h
def act(a):
    t = time.time(); r = post(f"/slots/0?action={a}", {"filename": f"slottest-{n}.bin"})
    print(f"{a}: {r.get('n_saved', r.get('n_restored'))} tokens, {(r.get('n_written') or r.get('n_read'))/2**20:.0f} MiB, {time.time()-t:.1f} s", flush=True)
if mode == "save":
    src = "".join(open(f, errors="replace").read() for f in sorted(glob.glob("/opt/llm/llama.cpp-master/src/llama-*.cpp"))[:12])
    txt = post("/detokenize", {"tokens": post("/tokenize", {"content": src[:n*6]})["tokens"][:n]})["content"]
    A = [{"role": "user", "content": txt + "\n\nWhat does this code do? Answer briefly."}]
    a, _ = ask("turn 1", A, 300); A += [{"role": "assistant", "content": a}, {"role": "user", "content": "Name three functions in it."}]
    act("save"); _, h = ask("turn 2", A, 128); json.dump([A, h], open(ref, "w"))
else:
    A, h = json.load(open(ref)); act("restore"); _, g = ask("turn 2 loaded", A, 128); print("same text:", g == h)
    A[-1]["content"] = "Which headers does it include?"; ask("edited turn 2", A, 128)
