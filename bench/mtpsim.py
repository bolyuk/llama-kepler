import sys, math
class np:
    mean = staticmethod(lambda x: sum(x)/max(len(x), 1))
C1, C2 = 24.4, 32.6
def load(f):
    R = []; T = 0
    for l in open(f):
        p = l.split()
        g = 'code' if (T % 6144) < 3072 else 'text'; T += 1 + int(p[3]) if p[0] == 'MTPR' else 0
        if p[0] != 'MTPR' or int(p[2]) < 1: continue       # suffix drafts
        n, acc, p1, p2 = int(p[2]), int(p[3]), float(p[4]), float(p[5])
        R.append((n, min(acc, 1), 1 if acc >= 2 else 0, p1, p2 if n >= 2 else 0, g))
    return R
def rate(R, pol):
    ms = tok = 0; two = 0
    ea, ej = 0.8, 0.5
    for n, a, j, p1, p2, g in R:
        k = pol(p1, ea, ej)
        ms += C2 if k == 2 else C1; tok += 1 + a + (j if k == 2 else 0); two += k == 2
        ea += (a - ea)/A
        if k == 2: ej += (j - ej)/A
        elif FORGET: ej += (0.5 - ej)/200
    return 1000*tok/ms, two/len(R)
A, FORGET = 32, False
L = {}
for f in ('v3log', 'v3logthink'):
    r = load(f + '.txt')
    for g in ('code', 'text'): L[f[2:] + ' ' + g] = [x for x in r if x[5] == g]
for f, R in L.items():
    N = len(R)
    print(f, N, 'n1 %.2f n2 %.2f' % (rate(R, lambda *x: 1)[0], rate(R, lambda *x: 2)[0]))
    # calibration by p1
    for lo, hi in ((0, .5), (.5, .8), (.8, .9), (.9, .95), (.95, .98), (.98, .995), (.995, 1.01)):
        S = [r for r in R if lo <= r[3] < hi]
        if S: print('  p1 %.3f-%.3f n %4d a %.3f joint %.3f' % (lo, hi, len(S), np.mean([r[1] for r in S]), np.mean([r[2] for r in S])))
def show(name, pol):
    out = []
    for f, R in L.items():
        # split in thirds is not aligned with the groups: report whole, then code (first half of a round) and text
        out.append('%s %.2f (%.0f%%)' % (f, *[x*s for x, s in zip(rate(R, pol), (1, 100))]))
    print('%-34s' % name, ' | '.join(out))
for t in (.5, .8, .9, .95, .98): show('gate p1 > %.2f' % t, lambda p1, ea, ej, t=t: 2 if p1 > t else 1)
for A in (16, 32, 64):
    for t in (.8, .85, .9): show('A %d ema_a > %.2f' % (A, t), lambda p1, ea, ej, t=t: 2 if ea > t else 1)
    for t in (.6, .7, .75, .8, .85): show('A %d p1*ema_a > %.2f' % (A, t), lambda p1, ea, ej, t=t: 2 if p1*ea > t else 1)

# measured round times (bench/roundq.py): by draft length and the one before
COST = {(1, 1): 23.7, (1, 2): 25.8, (2, 2): 31.5, (2, 1): 31.8}
def rate2(R, up, down, A):
    ms = tok = two = 0; ea, last = 0.8, 1
    for n, a, j, p1, p2, g in R:
        k = 2 if p1*ea > (down if last == 2 else up) else 1
        ms += COST[(k, last)]; last = k
        tok += 1 + a + (j if k == 2 else 0); two += k == 2; ea += (a - ea)/A
    return 1000*tok/ms, 100*two/len(R)
print('\nwith the cost of switching: up / down limit')
best = []
for A in (8, 16, 32, 64):
    for up in (0, .7, .75, .8, .85, .9, .93, 9):
        for down in (0, .6, .65, .7, .75, .8, .85, .9):
            if down > up or (up in (0, 9) and down): continue
            r = [rate2(R, up, down, A) for R in L.values()]
            best.append((sum(x[0] for x in r), A, up, down, r))
for b in [x for x in best if x[2] in (0, 9)][:2] + sorted(best, reverse=True)[:8]:
    print('A %2d up %.2f down %.2f  ' % b[1:4], ' | '.join('%s %.2f (%.0f%%)' % (f, *x) for f, x in zip(L, b[4])))
