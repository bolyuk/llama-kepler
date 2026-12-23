# prefill of one prompt: page faults, disk reads and CPU time of the server per batch of 1024
import json, sys, time, threading, urllib.request, subprocess, glob
U = sys.argv[1]; pid = int(subprocess.run("pgrep -f 'llama-server.*8099' | head -1", shell=True, capture_output=True, text=True).stdout)
def st():
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split(); io = dict(l.split(": ") for l in open(f"/proc/{pid}/io").read().strip().split("\n"))
    return int(f[9]), int(io["read_bytes"]), (int(f[11]) + int(f[12]))/100
src = "".join(open(f, errors="replace").read() for f in sorted(glob.glob("/opt/llm/llama.cpp-master/tools/server/*.cpp") + glob.glob("/opt/llm/llama.cpp-master/ggml/src/ggml-cpu/*.cpp")))
def run(tag, a, n):
    s0 = st(); t = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request(U + "/completion", json.dumps({"prompt": src[a:a+n], "n_predict": 1, "temperature": 0, "cache_prompt": False}).encode(), {"Content-Type": "application/json"}), timeout=900))
    s1 = st(); tm = d["timings"]; k = tm["prompt_n"]/1024
    print(f"{tag}: {tm['prompt_n']} tok, {tm['prompt_per_second']:.1f} t/s, {tm['prompt_ms']/k:.0f} ms per 1024; per 1024: major faults {(s1[0]-s0[0])/k:.0f}, disk {(s1[1]-s0[1])/k/1e6:.1f} MB, cpu {(s1[2]-s0[2])/k:.2f} s", flush=True)
for a, n in ((0, 45000), (60000, 45000)): run("new text ", a, n); run("same text", a, n)
