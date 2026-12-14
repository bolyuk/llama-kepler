import re, sys, collections
tf, cf, pf = sys.argv[1:4]
# test file order = perf order; counts file same order
counts = [int(l.split(' ',1)[0]) for l in open(cf) if l.strip()]
ops = [l.split(' ',1)[0] for l in open(tf) if l.strip()]
names = [l.rstrip().rsplit(' ',1)[-1] for l in open(tf) if l.strip()]
perf = {}
for l in open(pf):
    m = re.match(r"\s+(\w+)\(name=([^,]*),.*?(\d+\.\d+) us/run.*?(\d+(?:\.\d+)?) kB/run", l)
    if m: perf[m.group(2)] = (m.group(1), float(m.group(3)), float(m.group(4)))
by_op = collections.defaultdict(lambda: [0,0.0,0.0]); tot=0; miss=[]
for c, n in zip(counts, names):
    if n not in perf: miss.append(n); continue
    op, us, kb = perf[n]
    by_op[op][0]+=c; by_op[op][1]+=c*us; by_op[op][2]+=c*kb
    tot += c*us
print(f"sum of isolated op times per token: {tot/1000:.1f} ms  (missing: {miss})")
for op,(c,us,kb) in sorted(by_op.items(), key=lambda x:-x[1][1]):
    print(f"{op:22s} n={c:5d}  {us/1000:7.2f} ms  {100*us/tot:5.1f}%  avg {us/c:7.1f} us  {kb/1e6:6.2f} GB  -> {kb/1e3/us*1e3/1e3 if us else 0:6.1f} GB/s")
