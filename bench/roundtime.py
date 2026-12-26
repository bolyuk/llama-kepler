"""Mean time of a round by its number of drafts and those of the rounds before. usage: roundtime.py <file of draftlog.py, server with bench/roundtime.diff>"""
import sys
from collections import defaultdict
D = defaultdict(list); h = [None, None]
for l in open(sys.argv[1]):
    p = l.split()
    if len(p) < 11: continue
    n, a, us, c, t0, t1, t2 = int(p[2]), int(p[3]), int(p[6]), *map(int, p[7:11])
    if us < 80000 and None not in h: D[('n%d' % n, 'before n%d a%d' % h[1], 'c%d' % c)].append((us, t0, t1, t2, h[0][0]))
    h = [h[1], (n, a)]
print("round, round before, catch-up rows: count | ms whole = host + draft + verify, medians, and the mean")
for k in sorted(D):
    L = D[k]
    if len(L) >= 15:
        m = [sorted(x[i] for x in L)[len(L)//2]/1e3 for i in range(4)]
        print("%-28s %5d | %5.1f = %4.1f + %4.1f + %4.1f  mean %5.1f" % (" ".join(k), len(L), *m, sum(x[0] for x in L)/len(L)/1e3))
