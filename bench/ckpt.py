# restore of checkpoints: a chat, then the last user message changed several times (each restores the state in front of it), then an
# older one, then another chat and back. Prints a hash of each greedy answer: must not depend on how the states are copied
import hashlib, json, sys, urllib.request
U = sys.argv[1]
def post(p, d): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=900))
W = "the keeper of the old lighthouse walked down to the harbour and counted boats while rain fell over stones and nets".split()
doc = " ".join(W[(i*7 + i//11) % len(W)] + (" %d." % i if i % 13 == 0 else "") for i in range(2500))
def ask(m, what):
    r = post('/v1/chat/completions', {"messages": m, "max_tokens": 120, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    x = r['choices'][0]['message']['content'] or ''; t = r['timings']
    print("  %-22s cached %5d processed %5d in %6.0f ms  %s" % (what, t['cache_n'], t['prompt_n'], t['prompt_ms'], hashlib.md5(x.encode()).hexdigest()[:8]), flush=True)
    return {"role": "assistant", "content": x}
m = [{"role": "user", "content": "A text:\n" + doc + "\nWrite two sentences about it."}]
m.append(ask(m, "first"))
base = list(m)
for q in ["And what about the rain?", "Which animals could live there? Name three.", "Rewrite your answer as a short poem about boats."]: ask(base + [{"role": "user", "content": q}], "changed last message")
m.append({"role": "user", "content": "Count from one to ten in words."}); m.append(ask(m, "next turn")); m.append({"role": "user", "content": "Now backwards."}); ask(m, "next turn")
ask(base + [{"role": "user", "content": "And what about the rain?"}], "back two turns")
ask([{"role": "user", "content": "Explain in three sentences how a heat pump works."}], "another chat")
ask(m, "back to the first chat")
