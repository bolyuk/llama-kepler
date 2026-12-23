"""Copy from the start of a long prompt (~45k tokens): do suffix drafts still find it? usage: copytest.py <url> <tag> <file> [file ...]"""
import hashlib, json, sys, urllib.request
U, tag = sys.argv[1], sys.argv[2]
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800))
text = "\n".join(open(f, errors="replace").read() for f in sys.argv[3:])
tok = post("/tokenize", {"content": text})["tokens"][:45000]
text = post("/detokenize", {"tokens": tok})["content"]
b = {"messages": [{"role": "user", "content": text + "\n\nRepeat the first 60 lines of the text above exactly, without any comment."}], "max_tokens": 600, "temperature": 0,
     "chat_template_kwargs": {"enable_thinking": False}}
d = post("/v1/chat/completions", b); t = d["timings"]; a = d["choices"][0]["message"]["content"]
print(f"{tag}: prompt {t['prompt_n']} tok, answer {t['predicted_n']} tok {t['predicted_per_second']:.1f} t/s, drafted {t.get('draft_n')} accepted {t.get('draft_n_accepted')}, "
      f"text {hashlib.md5(a.encode()).hexdigest()[:6]}, in prompt: {a.strip()[:200] in text}")
