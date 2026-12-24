# prompt reuse in a chat with thinking: turns.py <url> [words in the first message]. The client sends only the answers back, as chat UIs do
import json, sys, time, urllib.request
U = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
def post(p, d): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=900))
W = "the keeper of the old lighthouse walked down to the harbour and counted boats while rain fell over stones and nets".split()
doc = " ".join(W[(i*7 + i//11) % len(W)] + (" %d." % i if i % 13 == 0 else "") for i in range(NW))
for reason in (True, False):
    m = [{"role": "system", "content": "You are a helpful assistant."}]
    for t, q in enumerate(["Here is a text:\n" + doc + "\nWhat number stands at its first sentence end?", "And which animals appear in it?", "Answer in one word: is it raining there?", "Thanks. Say goodbye."]):
        m.append({"role": "user", "content": q})
        t0 = time.time(); r = post('/v1/chat/completions', {"messages": m, "max_tokens": 1200, "temperature": 0}); x = r['choices'][0]['message']; tm = r['timings']
        print("  %s turn %d: prompt %d tokens, cached %d, processed %d in %.2f s, %d generated (%s)" % ("answer only " if reason else "with thinking", t + 1, tm['cache_n'] + tm['prompt_n'], tm['cache_n'], tm['prompt_n'], tm['prompt_ms']/1000, tm['predicted_n'], r['choices'][0]['finish_reason']), flush=True)
        a = {"role": "assistant", "content": x.get('content') or ''}
        if not reason and x.get('reasoning_content'): a['reasoning_content'] = x['reasoning_content']
        m.append(a)
