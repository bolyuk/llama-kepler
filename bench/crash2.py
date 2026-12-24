import json, sys, urllib.request, hashlib
U=sys.argv[1]
def post(p, d):
    try: return json.load(urllib.request.urlopen(urllib.request.Request(U+p, json.dumps(d).encode(), {'Content-Type':'application/json'}), timeout=120))
    except Exception as e: print("  FAILED", type(e).__name__, e); return None
def rep(name, r, txt):
    t=r['timings']; print("  %-28s n=%d cached=%d acc=%.3f %.2f t/s %s" % (name, t['predicted_n'], t.get('cache_n',-1), t['draft_n_accepted']/max(1,t['draft_n']), t['predicted_per_second'], hashlib.md5(txt.encode()).hexdigest()[:8]))
S="Write a long story about a lighthouse keeper"
# prompts of different length: every remainder of the prefix by 4
for extra in ["", " and", " and his", " and his old", " and his old dog"]:
    for k in range(2):
        r=post('/completion', {"prompt":S+extra+".","n_predict":1000,"temperature":0})
        if r is None: sys.exit()
        rep("completion +%d #%d" % (len(extra.split()),k), r, r['content'])
# two turns: the second question is sent again, then edited
m=[{"role":"user","content":"Name three colours."},{"role":"assistant","content":"Red, green, blue."}]
for q in ["Tell me a long story about them.", "Tell me a long story about them.", "Tell me a long tale about the sea."]:
    r=post('/v1/chat/completions', {"messages":m+[{"role":"user","content":q}],"max_tokens":1000,"temperature":0})
    if r is None: sys.exit()
    x=r['choices'][0]['message']; rep("chat turn 2", r, (x.get('reasoning_content') or '')+(x.get('content') or ''))
