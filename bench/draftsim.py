"""Which rule for one or two drafts per round? Replays the rounds of draftlog.py (always two drafts). usage: draftsim.py <rounds file>...
Prices at 0136, ms: 1 draft 22.2, 2 drafts 28.8 (ab243), two drafted but only one verified 22.2 + 1.9; a change of the width costs SW per pair of changes."""
import sys
from collections import defaultdict
C1, C2, C21, SW = 22.2, 28.8, 24.1, 2.4
D = defaultdict(lambda: defaultdict(list))   # group -> prompt -> rounds
for f in sys.argv[1:]:
    for l in open(f):
        g, i, n, a, p1, p2, us = l.split(); D[g][f + i].append((int(n), int(a), float(p1), float(p2)))
def play(R, rule):
    ms = tok = two = 0; ea, ej, last = 0.8, 0.5, 1
    for n, a, p1, p2 in R:
        if n != 2: continue                              # suffix drafts: the same for every rule
        k = rule(p1, p2, ea, ej, last)                   # 1, 2, or 21 = drafted two, verified one
        v = 2 if k == 2 else 1; ms += {1: C1, 2: C2, 21: C21}[k] + (SW/2 if v != last else 0); last = v
        tok += 1 + min(a, v); two += v == 2; ea += (min(a, 1) - ea)/16
        if k == 2: ej += ((a == 2) - ej)/16
    return ms, tok, two
groups = sorted(D)
def show(name, rule):
    out = []; w = []
    for g in groups:
        r = [play(R, rule) for R in D[g].values()]; ms, tok = sum(x[0] for x in r), sum(x[1] for x in r); out.append(1000*tok/ms); w.append(ms/tok)
    return name, out, w
base = show("1 draft", lambda *x: 1)
print("%-34s" % "relative to 1 draft, %", " ".join("%12s" % g for g in groups), "   mean  worst")
print("%-34s" % base[0], " ".join("%12.1f" % x for x in base[1]))
for g in groups:
    L = [r for R in D[g].values() for r in R if r[0] == 2]; print("  %-13s %5d rounds, p1 %.3f p12 %.3f" % (g, len(L), sum(r[1] > 0 for r in L)/len(L), sum(r[1] == 2 for r in L)/len(L)))
res = []
def add(name, rule):
    r = show(name, rule); rel = [100*(a/b - 1) for a, b in zip(r[1], base[1])]; res.append((sum(rel)/len(rel), min(rel), name, rel))
add("always 2", lambda *x: 2)
for up in (.55, .6, .65, .7, .75, .8, .85, .9):
    for dn in (.45, .5, .55, .6, .65, .7, .75, .8, .85, .9):
        if dn > up: continue
        for cut in (0, .25, .35, .45, .55):
            for jj in (0, 1):
                def rule(p1, p2, ea, ej, last, up=up, dn=dn, cut=cut, jj=jj):
                    if p1*ea < (dn if last == 2 else up): return 1
                    return 2 if p1*p2*(ea if jj else 1) >= cut else 21
                if cut or not jj: add("p1*ea > %.2f / %.2f, p1*p2%s > %.2f" % (up, dn, "*ea" if jj else "", cut), rule)
for m, w, n, rel in res[:1] + [x for x in res if "p1*p2 > 0.00" in x[2] and x[2][8:12] == x[2][15:19]] + sorted(res, reverse=True)[:12] + sorted((x for x in res if x[1] > -0.5), reverse=True)[:8]:
    print("%-46s" % n, " ".join("%+6.1f" % x for x in rel), "  %+.2f %+.1f" % (m, w))
