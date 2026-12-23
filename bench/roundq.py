import sys, collections
f=sys.argv[1]; D=collections.defaultdict(list); hist=[]
for l in open(f,errors='replace'):
    if not l.startswith('MTPT '): continue
    h,n,a,dt,dr,ve=map(int,l.split()[1:7])
    if hist and dt<60000: D[('mtp' if h else 'sam',n,'after '+('mtp%d'%hist[-1][1] if hist[-1][0] else 'sam%d'%hist[-1][1]))].append((dr/1e3,ve/1e3))
    hist.append((h,n,a))
q=lambda v,p: sorted(v)[min(len(v)-1,int(p*len(v)))]
for k in sorted(D):
    L=D[k]
    if len(L)<8: continue
    print('%-22s n %5d'%(' '.join(map(str,k)),len(L)),' draft '+' '.join('%5.1f'%q([x[0] for x in L],p) for p in (.1,.5,.9)),'mean %5.2f'%(sum(x[0] for x in L)/len(L)),' verify '+' '.join('%5.1f'%q([x[1] for x in L],p) for p in (.1,.5,.9)),'mean %5.2f'%(sum(x[1] for x in L)/len(L)))
