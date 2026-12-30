# Same prompt at temperature 0 again and again, another prompt in between (the KV table is emptied each time): are the texts the same?
# usage: kvrace.py <url> <file with a long text> [repeats] [tokens]
import sys, json, hashlib, urllib.request
U, F = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 5
T = int(sys.argv[4]) if len(sys.argv) > 4 else 500
txt = open(F, errors='replace').read()
docs = [txt[i*45000:(i + 1)*45000] for i in range(4)]
def ask(doc, q):
    b = {'messages': [{'role': 'user', 'content': doc + '\n\n' + q}], 'temperature': 0, 'max_tokens': T, 'cache_prompt': False}
    r = json.load(urllib.request.urlopen(urllib.request.Request(U + '/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=900))
    m = r['choices'][0]['message']; s = (m.get('reasoning_content') or '') + '|' + (m.get('content') or '')
    return s, r['timings']
first = {}
for r in range(N):
    for d in range(len(docs)):
        s, t = ask(docs[d], 'List the most important facts of this text, with the numbers.')
        a = first.setdefault(d, s)
        part = next((i for i, (x, y) in enumerate(zip(a, s)) if x != y), None if len(a) == len(s) else min(len(a), len(s)))
        print(f"round {r} doc {d}: {hashlib.md5(s.encode()).hexdigest()[:8]} prompt {t['prompt_n']} drafts {t.get('draft_n_accepted')}/{t.get('draft_n')} {t['predicted_per_second']:.1f} t/s", 'same' if part is None else f'parts at char {part}', flush=True)
