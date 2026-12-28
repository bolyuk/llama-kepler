import sys,re
cur={};rows=[];boot=''
for l in sys.stdin:
    if l.startswith('== '): boot=l.strip(); continue
    m=re.search(r'f_sim_best = ([\d.]+).*f_keep = ([\d.]+)',l)
    if m: cur={'sim':float(m[1]),'keep':float(m[2])}
    if 'LRU' in l and 'selected slot' in l: cur={'sim':0,'keep':0}
    if 'forcing full' in l: cur['full']=1
    if 'restored context checkpoint' in l: cur['rest']=1
    m=re.search(r'prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens',l)
    if m: cur['ms']=float(m[1]);cur['n']=int(m[2])
    m=re.search(r'stop processing: n_tokens = (\d+)',l)
    if m and 'n' in cur:
        rows.append((boot,l.split()[0],cur.get('sim'),cur.get('keep'),cur['n'],round(cur['ms']/1000,1),int(m[1]),cur.get('full',0),cur.get('rest',0))); cur={}
print('requests',len(rows),'prompt s total',round(sum(r[5] for r in rows)))
br=[r for r in rows if r[3] is not None and r[3]<0.99]
print('broken prefix',len(br),'s',round(sum(r[5] for r in br)))
print('boot time sim keep read_tokens sec ctx full restored')
for r in rows:
    if 1: print(*r)
