import re,collections,sys
tf,cf,pf=sys.argv[1:4]
cl=[l.split() for l in open(cf) if l.strip()]
tl=[l.split() for l in open(tf) if l.strip()]
perf={}
for l in open(pf):
    l=re.sub(r"\x1b\[[0-9;]*m","",l)
    m=re.match(r"\s+([A-Z_0-9]+)\(name=([^,]*),.*?sources=([A-Za-z0-9_]+)\[(\d+),(\d+)",l); us=re.search(r"([0-9.]+) us/run",l)
    if m and us: perf[(m.group(1),m.group(2))]=(m.group(3),int(m.group(4)),int(m.group(5)),float(us.group(1)))
# find enum id for each op name: name sets
byname=collections.defaultdict(set)
for t in tl: byname[t[-1]].add(t[0])
cand={}
for (o,n) in perf: cand[o]=cand.get(o,byname[n])&byname[n]
opname=collections.defaultdict(list)
for o,c in cand.items():
    if len(c)==1: opname[next(iter(c))].append(o)
    else: print("ambiguous",o,c)
tot=collections.defaultdict(float); agg=collections.defaultdict(lambda:[0,0.0])
for c,t in zip(cl,tl):
    ks=[(o,t[-1]) for o in opname.get(t[0],[]) if (o,t[-1]) in perf]
    if not ks: continue
    o,_=k=ks[0]
    ty,K,N,us=perf[k]; cnt=int(c[0]); tot[o]+=cnt*us
    if o in ("MUL_MAT","MUL_MAT_ID"): agg[(o,ty,K,N)][0]+=cnt; agg[(o,ty,K,N)][1]+=cnt*us
print("total %.2f ms"%(sum(tot.values())/1000))
for o,v in sorted(tot.items(),key=lambda x:-x[1])[:12]: print("  %-14s %.2f ms"%(o,v/1000))
for key,(c,us) in sorted(agg.items(),key=lambda x:-x[1][1]):
    ty,K,N=key[1:]; b={"q4_K":144,"q5_K":176,"q6_K":210,"q8_0":34}.get(ty,0)/256*K*N if ty!="q8_0" else 34/32*K*N
    print(key, "x%d"%c, "%.2f ms"%(us/1000), "%.1f us"%(us/c), "%.0f GB/s"%(b/(us/c)/1e3) if b else "")
