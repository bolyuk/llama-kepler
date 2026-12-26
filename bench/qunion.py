"""Prompt batches: share of the cells of a layer that any token of the batch selects, and the new ones against the batch before. usage: qunion.py <file of qdump.diff>"""
import sys, array
a = array.array('i'); a.frombytes(open(sys.argv[1], 'rb').read()); i = 0; last = {}; D = {}
while i + 4 <= len(a):
    layer, dec, top, n = a[i:i+4]; j = i + 4; i = j + n
    if dec: continue
    s = set(a[j:j+n]); p = last.get(layer); last[layer] = s
    if p is None or top < 4096: continue
    D.setdefault(top//16384*16, []).append((n/top, len(s - p)/top, layer, n))
mean = lambda x: sum(x)/len(x)
for k in sorted(D):
    L = D[k]; per = [mean([x[0] for x in L if x[2] == l]) for l in sorted({x[2] for x in L})]
    print("%4dk..: %4d calls, selected %3.0f %% of the cells (%6.0f), not in the batch before %3.0f %%; by layer %s" % (k, len(L), 100*mean([x[0] for x in L]), mean([x[3] for x in L]), 100*mean([x[1] for x in L]), " ".join("%.0f" % (100*p) for p in per)))
