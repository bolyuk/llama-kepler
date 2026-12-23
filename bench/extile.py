import sys,re,collections
for p in sys.argv[1:]:
    R=collections.defaultdict(lambda:[0,0,0,0]); T=0; n=0; t64=0
    for l in open(p,errors='replace'):
        m=re.match(r'EXH \S*?blk\.(\d+)\.ffn_gate_exps\S* (\d+) (.*)',l)
        if not m: continue
        c=list(map(int,m[3].split())); n+=1; T+=sum(c); t64+=sum(-(-x//64) for x in c)
        for w in (64,128,192,256):
            r=R[w]; r[0]+=sum(x//w*w for x in c); r[1]+=sum(x>=w for x in c); r[2]+=sum(x//w for x in c); r[3]+=sum(-(-(x%w)//64) for x in c)
    print(p.split('/')[-1],'tiles of 64 per call now',round(t64/n,1))
    for w,r in R.items(): print(f'  full tiles of {w}: {r[0]/T:.3f} of the pairs, {r[1]/n:.1f} experts to decode, {r[2]/n:.1f} tiles; left for the old kernel {r[3]/n:.1f} tiles of 64')
