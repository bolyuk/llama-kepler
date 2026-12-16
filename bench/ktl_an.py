import sys, collections
recs = [l.split() for l in open(sys.argv[1])]
recs = [(int(d), int(k), float(a), float(b), off, int(g)) for d, k, a, b, off, g in recs]
for dev in (0, 1):
    r = sorted([x for x in recs if x[0] == dev], key=lambda x: x[2])
    span = r[-1][3] - r[0][2]
    busy = sum(x[3] - x[2] for x in r)
    gaps = [(r[i+1][2] - r[i][3], r[i], r[i+1]) for i in range(len(r) - 1)]
    tot_gap = sum(g for g, _, _ in gaps if g > 0)
    print("dev %d: %d recs span %.2f ms busy %.2f (graphs %.2f, kernels %.2f) gaps %.2f" % (dev, len(r), span, busy,
          sum(x[3]-x[2] for x in r if x[1] == 1), sum(x[3]-x[2] for x in r if x[1] == 0), tot_gap))
    # gap histogram by (prev kind -> next kind)
    h = collections.defaultdict(lambda: [0, 0.0])
    for g, p, n in gaps:
        key = ("G" if p[1] else "K" + p[4]) + " -> " + ("G" if n[1] else "K" + n[4])
        h[key][0] += 1; h[key][1] += max(g, 0)
    for k, v in sorted(h.items(), key=lambda kv: -kv[1][1])[:6]:
        print("   %-24s n %5d gap %.2f ms (avg %.1f us)" % (k, v[0], v[1], 1000*v[1]/v[0]))
    # durations by kind
    d = collections.defaultdict(lambda: [0, 0.0])
    for x in r:
        key = "G" if x[1] else "K" + x[4] + " g" + str(x[5])
        d[key][0] += 1; d[key][1] += x[3] - x[2]
    for k, v in sorted(d.items(), key=lambda kv: -kv[1][1])[:5]:
        print("   dur %-24s n %5d %.2f ms (avg %.1f us)" % (k, v[0], v[1], 1000*v[1]/v[0]))
