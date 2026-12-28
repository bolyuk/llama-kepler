# two chats with the same long system prompt take turns: the outgoing one must come back from the prompt cache (0146): sharedbegin.py <url>
import json, sys, urllib.request
U = sys.argv[1]; W = "the keeper of the old lighthouse walked down to the harbour and counted boats while rain fell over stones and nets".split()
def text(n, s): return " ".join(W[(i * 7 + i // 11 + s) % len(W)] + (" %d." % (i + s) if i % 13 == 0 else "") for i in range(n))
S = "You are a careful assistant. House rules:\n" + text(6000, 1); M = {n: [{"role": "system", "content": S}] for n in "AB"}
for n, q in [("A", text(3000, 500) + "\nWhat was that about? One sentence."), ("B", text(3000, 900) + "\nWhat was that about? One sentence."), ("A", "Shorter."), ("B", "Shorter."), ("A", "In one word.")]:
    M[n].append({"role": "user", "content": q})
    r = json.load(urllib.request.urlopen(urllib.request.Request(U + '/v1/chat/completions', json.dumps({"messages": M[n], "temperature": 0, "max_tokens": 1500}).encode(), {'Content-Type': 'application/json'}), timeout=1800))
    m = r['choices'][0]['message']; t = r['timings']; a = {"role": "assistant", "content": m.get('content') or ''}
    if m.get('reasoning_content'): a['reasoning_content'] = m['reasoning_content']
    M[n].append(a); print("%s: from the cache %d, read %d in %.1f s" % (n, t['cache_n'], t['prompt_n'], t['prompt_ms'] / 1000), flush=True)
