# A6: is a round without a draft worth it after an unsure token? python3 gatesim.py <server log with MTPG lines>
import sys
R = []
for l in open(sys.argv[1], errors='replace'):
    p = l.split()
    if p and p[0] == 'MTPG' and p[1] == '1' and p[2] == '2' and int(p[7]) < 60000: R.append((min(int(p[4]), 1), float(p[5]), float(p[6])))
C, NOVER, NOHEAD = 22.62, 18.48, 17.03   # ms: draft verified; head runs but the draft is dropped; no head and one token
N = len(R); base = 1000*sum(1 + a for a, _, _ in R)/(N*C); print(N, 'rounds, acceptance %.3f, %.2f t/s' % (sum(a for a, _, _ in R)/N, base))
B = (0, .1, .15, .2, .25, .3, .35, .4, .45, .5, .6, .7, .8, .9, .97, 1.01)
for k, name in ((1, 'p1 of the head'), (2, 'p of the target token')):
    print(name)
    for lo, hi in zip(B, B[1:]):
        S = [r[0] for r in R if lo <= r[k] < hi]
        if S: print('  %.2f-%.2f  n %5d (%4.1f %%)  accepted %.2f' % (lo, hi, len(S), 100*len(S)/N, sum(S)/len(S)))
def rate(f):
    ms = tok = sk = 0
    for r in R:
        c = f(r); ms += c; sk += c != C; tok += 1 + (r[0] if c == C else 0)
    return 1000*tok/ms, 100*sk/N
for t in (.1, .15, .2, .25, .3, .35, .4, .45, .5):
    a, b = rate(lambda r: NOVER if r[1] < t else C), rate(lambda r: NOHEAD if r[2] < t else C)
    c = rate(lambda r: NOHEAD if r[2] < t else NOVER if r[1] < .25 else C)
    print('limit %.2f: p1 %+.2f %% (skips %.1f %%) | target p %+.2f %% (%.1f %%) | both, p1 < 0.25: %+.2f %%' % (t, 100*(a[0]/base-1), a[1], 100*(b[0]/base-1), b[1], 100*(c[0]/base-1)))
