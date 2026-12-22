#!/usr/bin/env python3
"""Per-round kernel table from two kprof3 runs of different length. usage: proftop.py <dir> <caseA> <roundsA> [<caseB> <roundsB>] [top]
case = file prefix (short,long lengths as prefix:short:long), rounds = rounds in the difference. With B: per-round B - A."""
import sys, re, collections, bisect
D = sys.argv[1]
syms = []
for l in open(D + "/nm.txt"):
    p = l.split(None, 2)
    if len(p) == 3 and p[1] in "tTwW": syms.append((int(p[0], 16), p[2].strip()))
syms.sort(); ad = [a for a, _ in syms]
def load(f):
    d = collections.defaultdict(lambda: [0.0, 0])
    for l in open(f):
        m = re.match(r"\s*([\d.]+) ms\s+(\d+)\s+[\d.]+ us\s+([0-9a-f]+) (\S+) (.*) ctx=(\d+) grid=(\d+) blk=(\d+)", l)
        if not m: continue
        i = bisect.bisect_right(ad, int(m[3], 16)) - 1
        n = syms[i][1] if "cuda" in m[4] and i >= 0 else m[5]
        n = re.sub(r"\(anonymous namespace\)::|__device_stub__|^void ", "", n); n = re.sub(r"\(.*", "", n)
        k = (m[6], n[:80]); d[k][0] += float(m[1]); d[k][1] += int(m[2])
    return d
def diff(case, rounds):
    c, a, b = case.split(":"); A, B = load(f"{D}/{c}-{a}.txt"), load(f"{D}/{c}-{b}.txt")
    return {k: ((B[k][0] - A[k][0]) / rounds, (B[k][1] - A[k][1]) / rounds) for k in B}
x = diff(sys.argv[2], float(sys.argv[3])); two = len(sys.argv) > 5
y = diff(sys.argv[4], float(sys.argv[5])) if two else {}
top = int(sys.argv[6 if two else 4]) if len(sys.argv) > (6 if two else 4) else 25
for c, nm in zip("0123", ("target K40m", "target K40c", "draft K40m", "draft K40c")):
    ks = {k for k in list(x) + list(y) if k[0] == c}
    if not ks: continue
    g = lambda d, k: d.get(k, (0, 0))
    print(f"== {nm}: {sum(g(x,k)[0] for k in ks):.2f} ms, {sum(g(x,k)[1] for k in ks):.0f} launches" + (f" -> {sum(g(y,k)[0] for k in ks):.2f} ms" if two else ""))
    for k in sorted(ks, key=lambda k: -abs(g(y,k)[0] - g(x,k)[0]) if two else -g(x,k)[0])[:top]:
        print(f"  {g(x,k)[0]:7.3f}" + (f" -> {g(y,k)[0]:7.3f} ({g(y,k)[0]-g(x,k)[0]:+.3f})" if two else "") + f" ms {g(x,k)[1]:6.1f}x  {k[1]}")
