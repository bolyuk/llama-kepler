#!/usr/bin/env python3
"""Align two KG_NODE_HASH files by op / shape / name and print the first nodes whose output differs. usage: hashcmp.py <a> <b> [max]"""
import sys, re, difflib
A, B = [[l.rstrip('\n') for l in open(f)] for f in sys.argv[1:3]]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 15
key = lambda l: re.sub(r'node_\d+', 'node', l.rsplit(' ', 1)[0])
ka, kb = [key(l) for l in A], [key(l) for l in B]
# local alignment in blocks: difflib is quadratic
i = j = n = same = 0
while i < len(ka) and j < len(kb):
    if ka[i] == kb[j]:
        if A[i].split()[-1] != B[j].split()[-1]:
            n += 1
            if n <= N: print(f'{i}/{j} DIFF {ka[i]}  {A[i].split()[-1]} {B[j].split()[-1]}')
        else: same += 1
        i += 1; j += 1; continue
    best = min(((d + e, d, e) for d in range(40) for e in range(40) if i + d < len(ka) and j + e < len(kb) and ka[i+d:i+d+4] == kb[j+e:j+e+4]), default=None)
    if best is None: print('lost alignment at', i, j, ka[i], '|', kb[j]); break
    if n < N: print(f'{i}/{j} only a: {[k[:60] for k in ka[i:i+best[1]]]} only b: {[k[:60] for k in kb[j:j+best[2]]]}')
    i += best[1]; j += best[2]
print('same', same, 'different', n)
