# graft40.py cmp A B [C...]  : hash every blk.40.* tensor's bytes in each file, show which differ
# graft40.py put DST SRC     : overwrite DST's blk.40.* tensor bytes in place with SRC's (same names/types/shapes required)
import sys, os, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufmini import parse
BS = {0:(1,4),1:(1,2),8:(32,34),12:(256,144),13:(256,176),14:(256,210),20:(32,18),23:(256,136),30:(1,2)}
def spans(p):
    g = parse(p); out = {}
    for n, d, t, o in g['tens']:
        if not n.startswith('blk.40.'): continue
        ne = 1
        for x in d: ne *= x
        b, s = BS[t]; out[n] = (t, tuple(d), g['data0'] + o, ne // b * s)
    return out
def h(p, off, n):
    f = open(p, 'rb'); f.seek(off); return hashlib.sha256(f.read(n)).hexdigest()[:12]
mode, files = sys.argv[1], sys.argv[2:]
S = [spans(p) for p in files]
for s in S[1:]:
    assert set(s) == set(S[0]), 'tensor sets differ'
    for n in s: assert s[n][:2] == S[0][n][:2] and s[n][3] == S[0][n][3], n
if mode == 'cmp':
    nd = 0
    for n in sorted(S[0]):
        hs = [h(p, s[n][2], s[n][3]) for p, s in zip(files, S)]
        same = len(set(hs)) == 1; nd += not same
        print(f'{n:40s} {S[0][n][3]/2**20:7.1f}M', ' '.join(hs), '' if same else '  DIFF')
    print('differ:', nd, 'of', len(S[0]))
elif mode == 'put':
    dst, src = files; sd, ss = S
    with open(dst, 'r+b') as fd, open(src, 'rb') as fs:
        for n in sorted(sd):
            fs.seek(ss[n][2]); data = fs.read(ss[n][3]); fd.seek(sd[n][2]); fd.write(data)
        fd.flush(); os.fsync(fd.fileno())
    print('grafted', len(sd), 'tensors')
