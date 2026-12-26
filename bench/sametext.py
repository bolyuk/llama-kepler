"""Is a greedy answer the same every time? Prompts repeated on a running server, T = 0. usage: sametext.py <url> <tag> [repeats] [tokens]
prints per prompt: number of different texts and of different draft counts (they show a changed rounding earlier than the text), how often the most common one came, where the others leave it (token)"""
import collections, json, sys, urllib.request
U, tag = sys.argv[1:3]; R = int(sys.argv[3]) if len(sys.argv) > 3 else 8; N = int(sys.argv[4]) if len(sys.argv) > 4 else 300
P = ["Write a Python class for an LRU cache with get, put and a max size, plus unit tests. Only code.",
     "Tell a short story about a lighthouse keeper who discovers a message in a bottle.",
     "Объясни подробно, как работает протокол TCP: установка соединения, управление потоком и контроль перегрузки."]
T = [[] for _ in P]; D = [set() for _ in P]
for r in range(R):
    for i, p in enumerate(P):
        b = {"prompt": "<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", "n_predict": N, "temperature": 0, "cache_prompt": False, "return_tokens": True}
        d = json.load(urllib.request.urlopen(urllib.request.Request(U + "/completion", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
        T[i].append(tuple(d["tokens"])); s = d["timings"]; D[i].add((s.get("draft_n"), s.get("draft_n_accepted")))
out = []
for L, ds in zip(T, D):
    c = collections.Counter(L); top, n = c.most_common(1)[0]
    at = sorted(next((k for k in range(min(len(x), len(top))) if x[k] != top[k]), -1) for x in L if x != top)
    out.append("%d texts, %d draft counts, %d of %d the same%s" % (len(c), len(ds), n, len(L), ", others leave at token " + " ".join(map(str, at)) if at else ""))
print("%-16s %s" % (tag, " | ".join(out)), flush=True)
