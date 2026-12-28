# prompt reuse after a turn with many tool calls: toolloop.py <url> [words in the first message] [rounds]
# keep: the client sends everything back with the thinking (coding agent). drop: only the final answers (chat app)
import json, sys, urllib.request
U = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 9000; N = int(sys.argv[3]) if len(sys.argv) > 3 else 12
W = "the keeper of the old lighthouse walked down to the harbour and counted boats while rain fell over stones and nets".split()
def text(n, s): return " ".join(W[(i * 7 + i // 11 + s) % len(W)] + (" %d." % (i + s) if i % 13 == 0 else "") for i in range(n))
def post(d):
    r = json.load(urllib.request.urlopen(urllib.request.Request(U + '/v1/chat/completions', json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=1800)); return r['choices'][0]['message'], r['timings']
TOOLS = [{"type": "function", "function": {"name": "read_page", "description": "Returns one page of the logbook", "parameters": {"type": "object", "properties": {"page": {"type": "integer"}}, "required": ["page"]}}}]
for mode in ("keep", "drop"):
    full = [{"role": "system", "content": "You are a careful assistant. Mode %s." % mode}]; short = list(full)
    for t, q in enumerate(["Notes, not important now:\n" + text(NW, 3) + "\n\nThe logbook has %d pages. Read every page with read_page, one page per call, in order. Then name the page that mentions a whale." % N,
                           "Thanks. Now read page 2 once more and tell me its first word.", "In one word: did page 1 mention a whale?"]):
        full.append({"role": "user", "content": q}); short.append(full[-1]); rounds = 0; m = list(full if mode == "keep" else short)
        while True:
            a, tm = post({"messages": m, "tools": TOOLS, "max_tokens": 1500, "temperature": 0})
            if rounds == 0: print("%s, message %d: prompt %d, from the cache %d, read %d in %.1f s" % (mode, t + 1, tm['cache_n'] + tm['prompt_n'], tm['cache_n'], tm['prompt_n'], tm['prompt_ms'] / 1000), end="", flush=True)
            x = {"role": "assistant", "content": a.get('content') or ''}
            if a.get('reasoning_content'): x['reasoning_content'] = a['reasoning_content']
            if a.get('tool_calls'): x['tool_calls'] = a['tool_calls']
            m.append(x)
            if not a.get('tool_calls') or rounds > N + 6: break
            rounds += 1
            for c in a['tool_calls']:
                try: p = int(json.loads(c['function']['arguments']).get('page', 0))
                except Exception: p = 0
                m.append({"role": "tool", "tool_call_id": c.get('id', ''), "content": "Page %d. %s%s" % (p, text(450, p * 100), " A whale was seen." if p == 5 else "")})
        print(" | %d tool rounds, end at %d tokens, answer %r" % (rounds, tm['cache_n'] + tm['prompt_n'] + tm['predicted_n'], (a.get('content') or '')[-60:]), flush=True)
        if mode == "keep": full = m
        else: short.append({"role": "assistant", "content": a.get('content') or ''}); full = list(short)
