"""Offline test of suffix-drafter rules on logged rounds: samsim.py <log with KG_MTP_SAM=0> <log with KG_MTP_SAM=1> (bench/sam-log.diff).
The text comes from the first log; the head's hit or miss at a position too (positions that were never the start of a round: hit). Round prices come from both logs."""
import sys, statistics as st
def load(f):
    Q = []; cur = None
    for l in open(f, errors='replace'):
        p = l.split()
        if not p or not p[0].startswith('SG'): continue
        if p[0] == 'SGB': cur = {'t': [], 'r': [], 'n0': 0, 'last': None}; Q.append(cur)
        elif p[0] == 'SGR': cur['r'].append((cur['pos'], int(p[1]), int(p[2]), int(p[3]), [int(x) for x in p[4:]]))
        elif p[0] == 'SGT':
            cur['t'] += [int(x) for x in p[1:]]
            if not cur['n0']: cur['n0'] = len(cur['t'])
        elif p[0] == 'SGL': cur['pos'] = len(cur['t']); cur['last'] = int(p[1])
    for q in Q:
        if q['last'] is not None: q['t'].append(q['last'])
    return [q for q in Q if len(q['r']) > 20]
class SAM:
    def __init__(s): s.link = [-1]; s.len = [0]; s.ep = [-1]; s.pp = [-1]; s.nx = [{}]; s.toks = []; s.last = 0; s.q = 0; s.l = 0
    def adv(s, c):
        a, l = s.q, s.l
        while a and c not in s.nx[a]: a = s.link[a]; l = s.len[a]
        if c in s.nx[a]: s.q = s.nx[a][c]; s.l = l + 1
        else: s.q = 0; s.l = 0
    def ext(s, c):
        pos = len(s.toks); s.toks.append(c); cur = len(s.link)
        s.link.append(0); s.len.append(s.len[s.last] + 1); s.ep.append(pos); s.pp.append(-1); s.nx.append({}); p = s.last
        while p != -1 and c not in s.nx[p]: s.nx[p][c] = cur; p = s.link[p]
        if p != -1:
            q = s.nx[p][c]
            if s.len[p] + 1 == s.len[q]: s.link[cur] = q
            else:
                k = len(s.link); s.link.append(s.link[q]); s.len.append(s.len[p] + 1); s.ep.append(s.ep[q]); s.pp.append(s.pp[q]); s.nx.append(dict(s.nx[q]))
                while p != -1 and s.nx[p].get(c) == q: s.nx[p][c] = k; p = s.link[p]
                s.link[q] = s.link[cur] = k
        k = s.link[cur]
        if k > 0 and s.ep[k] != pos: s.pp[k] = s.ep[k]; s.ep[k] = pos
        s.last = cur
    def look(s, c):
        a, l = s.q, s.l; n = len(s.toks)
        while a and c not in s.nx[a]: a = s.link[a]; l = s.len[a]
        if c not in s.nx[a]: return 0, -1
        k = s.nx[a][c]; e = s.ep[k]
        return l + 1, (e if e >= 0 and e + 1 < n else s.pp[k])
A, B = load(sys.argv[1]), load(sys.argv[2])
# prices: a suffix round by its drafted tokens; a head round by the rows that wait for the head (accepted tokens + 1 of every suffix round since the last one)
PS, PH = {}, {}
for f in sys.argv[2:]:
    for q in load(f):
        rows = 0
        for pos, src, na, dt, d in q['r']:
            if dt < 60000 and d:
                if src: PS.setdefault(len(d), []).append(dt/1000)
                else: PH.setdefault(rows if rows < 5 else 5 + (rows - 5)//8*8, []).append(dt/1000)
            rows = rows + na + 1 if src else 0
S = {k: sum(v)/len(v) for k, v in PS.items()}; HP = {k: sum(v)/len(v) for k, v in PH.items() if len(v) > 2}; H = HP[0]
print('ms per suffix round by drafted tokens: ' + ', '.join('%d: %.1f (%d)' % (k, v, len(PS[k])) for k, v in sorted(S.items())))
print('ms per head round by waiting rows: ' + ', '.join('%d: %.1f (%d)' % (k, v, len(PH[k])) for k, v in sorted(HP.items())))
def price(rows): return HP[max(k for k in HP if k <= rows)]
CAP = 16
print('suffix rounds of the real run: ' + ', '.join('%d drafted: %d rounds, accepted %s' % (n, len(v), [v.count(i) for i in range(n + 1)]) for n in (1, 2, 3) for v in [[r[2] for q in B for r in q['r'] if r[1] == 1 and len(r[4]) == n]]))
# all positions once: match length, end position, how many tokens would be right
for q in A:
    t, n0 = q['t'], q['n0']; q['hit'] = {pos: na for pos, src, na, dt, d in q['r'] if src == 0 and d}
    s = SAM(); m = {}
    for i, c in enumerate(t):
        if i >= n0:
            p, e = s.look(c); g = 0
            if e >= 0:
                while g < 3 and e + 1 + g < i and i + 1 + g < len(t) and t[e + 1 + g] == t[i + 1 + g]: g += 1
            m[i] = (p, e, g, min(3, i - 1 - e) if e >= 0 else 0)
        s.adv(c); s.ext(c)
    q['m'] = m
buck = {}
for q in A:
    for i, (p, e, g, av) in q['m'].items():
        if av > 0: k = min(p, 40) if p < 16 else 16 if p < 24 else 24 if p < 40 else 40; buck.setdefault(k, []).append((g, q['hit'].get(i, 1)))
print('match length: positions, right first token / 2 / 3, head right there')
for k, v in sorted(buck.items()): print('  %3d%s %6d  %.2f %.2f %.2f  %.2f' % (k, '+' if k >= 16 else ' ', len(v), *(sum(g >= j for g, _ in v)/len(v) for j in (1, 2, 3)), sum(h for _, h in v)/len(v)))
def run(q, want, guard=None):
    i = q['n0']; ms = 0; t = q['t']; lock = None; st_ = {}; n0 = i; rows = 0
    while i < len(t) - 1:
        p, e, g, av = q['m'][i]; lk = False
        if lock is not None and lock < i - 1 and t[lock] == t[i]:
            lk = True; e = lock; g = 0; av = min(3, i - 1 - e)
            while g < 3 and e + 1 + g < i and i + 1 + g < len(t) and t[e + 1 + g] == t[i + 1 + g]: g += 1
        n = min(want(p, lk, i), av) if e >= 0 and rows + 4 <= CAP else 0; key = None
        if n and guard: n, key = guard(n, p, lk, i, t, e, st_)
        if n > 0:
            a = min(g, n); ms += S[n]; rows += a + 1; lock = e + n + 1 if a == n else None
            if guard and a == 0: st_[key] = i; st_['z'] = st_.get('z', 0) + 1; st_['at'] = i
            elif guard: st_['z'] = 0
            i += a + 1
        else: ms += price(rows); rows = 0; lock = None; i += 1 + q['hit'].get(i, 1)
    return i - n0, ms
def rate(want, guard=None):
    R = [run(q, want, guard) for q in A]; return 1000*sum(r[0] for r in R)/sum(r[1] for r in R), [1000*r[0]/r[1] for r in R]
now = lambda M, a=2, b=4: (lambda p, lk, i: 3 if lk or p >= M + b else 2 if p >= M + a else 1 if p >= M else 0)
for CAP in (16, 32, 64, 120): print('up to %3d waiting rows: %.2f t/s, per text %s' % (CAP, *(lambda r: (r[0], ' '.join('%.1f' % x for x in r[1])))(rate(now(12)))))
base, each = rate(now(12)); print('rules of today: %.2f t/s, per text %s' % (base, ' '.join('%.1f' % x for x in each)))
off, e0 = rate(lambda *a: 0); print('no suffix drafts: %+.2f %%, per text %s' % (100*(off/base - 1), ' '.join('%.1f' % x for x in e0)))
def show(name, *a):
    r, e = rate(*a); print('  %-58s %+.2f %%   per text %s' % (name, 100*(r/base - 1), ' '.join('%+.1f' % (100*(x/y - 1)) for x, y in zip(e, each))))
for M in (6, 8, 10, 14, 16, 20, 24, 32): show('minimum %d' % M, now(M))
for a, b in ((0, 0), (0, 2), (0, 4), (1, 2), (4, 8), (8, 16)): show('minimum 12, 2 tokens from +%d, 3 from +%d' % (a, b), now(12, a, b))
def ring(ttl): 
    def f(n, p, lk, i, t, e, s): k = (t[e + 1], t[i], t[i - 1]); return (0 if k in s and i - s[k] < ttl else n), k
    return f
def cool(n0):
    def f(n, p, lk, i, t, e, s): return (0 if s.get('z', 0) and not lk and i - s['at'] < n0 << min(s['z'], 5) else n), None
    return f
for x in (32, 128, 1024): show('no retry of a rejected continuation within %d tokens' % x, now(12), ring(x))
for x in (4, 8, 16): show('pause after a miss, %d tokens, doubling' % x, now(12), cool(x))
for L in (8192, 32768): show('minimum 20 beyond %d tokens' % L, lambda p, lk, i, L=L: now(20 if i > L else 12)(p, lk, i))
for M in (12, 16, 20, 24):
    show('minimum %d, always 3' % M, now(M, 0, 0))
    show('minimum %d, always 3, no retry within 1024' % M, now(M, 0, 0), ring(1024))
    show('minimum %d, always 3, pause 8 doubling' % M, now(M, 0, 0), cool(8))
