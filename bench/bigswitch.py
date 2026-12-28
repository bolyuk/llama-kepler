# back to a 380k chat after another chat, with the disk cache: bigswitch.py <url> first|again. Document of tasks.py more400
import json, os, random, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import tasks
U = sys.argv[1]; doc, qs = tasks.long_doc(random.Random(9), 318000); sm, sq = tasks.long_doc(random.Random(1), 15000)
def ask(name, d, q, a):
    t = time.time(); r = tasks.post(U, {"messages": [{"role": "user", "content": "Read this document.\n\n" + d + "\n\nUse only the document. " + q + tasks.FIN}], "temperature": 0, "max_tokens": 3000}); tm = r['timings']; t = time.time() - t
    av = open('/proc/meminfo').read().split('MemAvailable:')[1].split()[0]
    print(f"{name:28s} {t:7.1f} s, before the first token {t - tm['predicted_ms'] / 1000:7.1f} s, read {tm['prompt_n']:6d}, from the cache {tm.get('cache_n', 0):6d}, {tm['predicted_per_second']:.1f} t/s, {'right' if tasks.grade_final(r['choices'][0]['message'].get('content') or '', a) else 'WRONG'}, available {int(av) // 1024} MiB", flush=True)
if sys.argv[2] == 'first':
    ask("380k document", doc, *qs[0]); ask("another question", doc, *qs[2]); ask("small chat", sm, *sq[0]); ask("back to the 380k chat", doc, *qs[1]); ask("small chat", sm, *sq[1])
else: ask("after a restart, 380k chat", doc, *qs[4]); ask("small chat", sm, *sq[2])
