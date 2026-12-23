#!/usr/bin/env python3
"""Fail when a kernel starts to spill registers (STACK / LOCAL > 0) that did not before.

spillgate.py <libggml-cuda.so> [baseline.txt]     check against the baseline (default: spill-baseline.txt next to this file)
spillgate.py <libggml-cuda.so> --write            write the baseline
Needs cuobjdump of CUDA 11.8 (CUDA=/opt/llm/cuda-11.8). Spills go to DRAM on Kepler and are silent otherwise.
"""
import os, re, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
args = [a for a in sys.argv[1:] if a != "--write"]
if not args:
    sys.exit(__doc__)
base = args[1] if len(args) > 1 else os.path.join(here, "spill-baseline.txt")
tool = os.path.join(os.environ.get("CUDA", "/opt/llm/cuda-11.8"), "bin", "cuobjdump")
out = subprocess.run([tool, "--dump-resource-usage", args[0]], capture_output=True, text=True, errors="replace").stdout

use, name = {}, None
for l in out.splitlines():
    m = re.match(r"\s*Function (\S+):", l)
    if m:
        name = m[1]
        continue
    m = re.search(r"REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", l)
    if m and name:
        reg, stack, local = map(int, m.groups())
        old = use.get(name, (0, 0, 0))
        use[name] = (max(reg, old[0]), max(stack, old[1]), max(local, old[2]))
        name = None
if not use:
    sys.exit("no kernels found in " + args[0])

spill = {k: v for k, v in use.items() if v[1] or v[2]}
if "--write" in sys.argv:
    with open(base, "w") as f:
        f.writelines(f"{k} {v[1]} {v[2]}\n" for k, v in sorted(spill.items()))
    print(f"{len(use)} kernels, {len(spill)} with STACK/LOCAL > 0 written to {base}")
    sys.exit(0)

known = {}
for l in open(base):
    k, s, lo = l.split()
    known[k] = (int(s), int(lo))
bad = {k: v for k, v in spill.items() if v[1] > known.get(k, (0, 0))[0] or v[2] > known.get(k, (0, 0))[1]}
print(f"{len(use)} kernels, {len(spill)} with STACK/LOCAL > 0, {len(bad)} new or larger")
if bad:
    d = subprocess.run(["c++filt"], input="\n".join(bad), capture_output=True, text=True).stdout.splitlines()
    for n, v in zip(d, bad.values()):
        print(f"SPILL reg {v[0]} stack {v[1]} local {v[2]}  {n[:160]}")
    sys.exit(1)
