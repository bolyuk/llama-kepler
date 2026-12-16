import sys, collections
for f in sys.argv[1:]:
    per = collections.defaultdict(list); n = 0; tot = 0
    for line in open(f, errors="replace"):
        if not line.startswith("KGI "): continue
        p = line.split(); name = p[1]; v = list(map(int, p[2:]))
        k = len(v) // 2; a, b = set(v[:k]), set(v[k:])
        u = len(a | b); per[name].append(u); tot += u; n += 1
    if not n: print(f, "no data"); continue
    lay = sorted(per.items(), key=lambda x: sum(x[1]) / len(x[1]))
    print(f"{f}: passes*layers {n}, mean union {tot/n:.2f} of 16 (k=8), shared {16 - tot/n:.2f}")
    print("  lowest:", [(nm.split('-')[-1], round(sum(x)/len(x), 1)) for nm, x in lay[:3]],
          "highest:", [(nm.split('-')[-1], round(sum(x)/len(x), 1)) for nm, x in lay[-3:]])
