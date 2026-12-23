import sys,re,collections
# for each kernel: integer divisions (RCP fed by an I2F of an integer within 12 instructions) outside / inside a loop body (between a backward branch and its target)
f=None; F=collections.OrderedDict()
for l in sys.stdin:
    m=re.search(r'Function : (\S+)',l)
    if m: f=m[1]; F.setdefault(f,[]); continue
    if not f: continue
    m=re.search(r'/\*([0-9a-f]{4,})\*/\s+(.*?);',l)
    if m: F[f].append((int(m[1],16),m[2]))
for k,I in F.items():
    if not re.search(sys.argv[1],k): continue
    loops=[]
    for a,t in I:
        m=re.search(r'BRA(?:\.\w+)* .*?0x([0-9a-f]+)',t)
        if m and int(m[1],16)<=a and int(m[1],16)!=a: loops.append((int(m[1],16),a))
    o=i=0
    for n,(a,t) in enumerate(I):
        if 'RCP' in t and 'F64' not in t and any(re.search(r'I2F\.F32\.[US]32|I2F\..*RP',x) for _,x in I[max(0,n-12):n]):
            if any(b<=a<=e for b,e in loops): i+=1
            else: o+=1
    if o or i: print(k,'outside',o,'in loop',i,'of',len(I))
