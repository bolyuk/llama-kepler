"""Prompt speed on text the page cache has not seen. usage: ppcold.py <url> <tokens> <n_texts>; run after 'ppcold.py drop <gguf>' and a server start"""
import glob, hashlib, json, os, sys, urllib.request
if sys.argv[1] == "drop":
    fd = os.open(sys.argv[2], os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); sys.exit()
U, N, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
def sectors():
    for l in open("/proc/diskstats"):
        f = l.split()
        if f[2] == "sda": return int(f[5])
src = "".join(open(f, errors="replace").read() for f in sorted(glob.glob("/opt/llm/llama.cpp-master/src/*.cpp")))
tok = post("/tokenize", {"content": src})["tokens"]
assert len(tok) >= N*T, len(tok)
for i in list(range(T)) + [0]:
    s = sectors()
    r = post("/completion", {"prompt": tok[i*N:(i+1)*N], "n_predict": 16, "temperature": 0, "cache_prompt": False}); t = r["timings"]
    print("  text %d: %d tokens, %.2f s, %.1f t/s, %d MiB read, %s" % (i, t["prompt_n"], t["prompt_ms"]/1000, t["prompt_per_second"], (sectors() - s)/2048, hashlib.md5(r["content"].encode()).hexdigest()[:8]), flush=True)
