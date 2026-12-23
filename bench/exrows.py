"""Cell lists of neighbouring queries (KG_DUMP_ROWS file) and tokens per expert (EXH lines of the log).
usage: exrows.py rows.bin log"""
import sys, struct, re, array, collections
def rows(p):
    S=collections.defaultdict(lambda:[0,0.0,0]); shapes=collections.Counter()
    with open(p,'rb') as f:
        while True:
            h=f.read(40)
            if len(h)<40: break
            d=struct.unpack('<5q',h); n=d[0]*d[1]*d[2]*d[3]; a=array.array('i'); a.frombytes(f.read(4*n)); shapes[d[:4]]+=1
            k=d[0]; q=n//k
            if q<64: continue
            L=[None]*q
            for i in range(0,q-8,max(8,q//32)//8*8):
                for j in range(i,i+8):
                    if L[j] is None:
                        r=a[j*k:(j+1)*k]; c=r[-1] if 0<r[-1]<k else k-1; L[j]={x for x in r[:c] if x>=0}
                m=sum(len(L[j]) for j in range(i,i+8))/8
                for g in (2,4,8):
                    u=len(set().union(*L[i:i+g])); s=S[g]; s[0]+=1; s[1]+=u/m; s[2]+=m
    print('shapes',dict(shapes.most_common(6)))
    for g,(n,u,m) in sorted(S.items()): print(f'{g} neighbours: union / one list {u/n:.3f}  (mean list {m/n:.0f}, {n} groups)  -> cells read per query {u/n/g:.3f}')
def exps(p):
    D=collections.defaultdict(list)
    for l in open(p,errors='replace'):
        m=re.match(r'EXH (\S*?blk\.(\d+)\.ffn_gate_exps\S*) (\d+) (.*)',l)
        if m: D[int(m[2])].append((int(m[3]),list(map(int,m[4].split()))))
    if not D: print('no EXH'); return
    H=[0]*5; tot=0; act=[]; stat={10:[],50:[]}; big=[0,0]
    for l,b in sorted(D.items()):
        for n,c in b:
            t=sum(c); tot+=t; act.append(sum(x>0 for x in c))
            for i,th in enumerate((32,64,128,256,512)): H[i]+=sum(x for x in c if x>=th)
        h=len(b)//2
        if h:
            a=[sum(x) for x in zip(*[c for _,c in b[:h]])]; z=[sum(x) for x in zip(*[c for _,c in b[h:]])]
            o=sorted(range(len(a)),key=lambda i:-a[i])
            for k in stat: stat[k].append(sum(z[i] for i in o[:k])/sum(z))
    print('layers',len(D),'batches',len(next(iter(D.values()))),'tokens',next(iter(D.values()))[0][0],'active experts',round(sum(act)/len(act),1))
    print('share of token-expert pairs in experts with >= 32/64/128/256/512 tokens in the batch:',' '.join(f'{x/tot:.3f}' for x in H))
    for k,v in stat.items():
        if v: print(f'top {k} per layer chosen on the first half, share in the second half: {sum(v)/len(v):.3f}')
rows(sys.argv[1]) if sys.argv[1]!="-" else None; exps(sys.argv[2])
