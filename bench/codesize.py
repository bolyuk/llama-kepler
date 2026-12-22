"""Code size and registers of the kernels in a library: codesize.py <lib> [regex]. Straight-line code is fetched cold in every launch."""
import subprocess, sys, re
o = subprocess.run(["/opt/llm/cuda-11.8/bin/cuobjdump", "-elf", sys.argv[1]], capture_output=True, text=True, errors="replace").stdout
rows = {}
for l in o.splitlines():
    m = re.match(r"\s*[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)\s.*PROGBITS\s+(.*)\s\.text\.(\S+)$", l)
    if m: rows[m[3]] = (int(m[1], 16), int(m[2].split()[-1], 16) >> 24)
n = list(rows); d = subprocess.run(["c++filt"], input="\n".join(n), capture_output=True, text=True).stdout.split("\n")
for (k, (s, r)), name in sorted(zip(rows.items(), d), key=lambda t: -t[0][1][0]):
    name = re.sub(r"\(.*", "", re.sub(r"^void |\(anonymous namespace\)::", "", name))
    if len(sys.argv) < 3 or re.search(sys.argv[2], name): print(s, r, name[:110])
