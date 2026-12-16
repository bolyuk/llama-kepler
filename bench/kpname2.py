import sys,subprocess,re,os
syms={}
def load(lib):
    if lib in syms: return
    d={}
    for l in subprocess.run(["nm","-C","--defined-only",lib],capture_output=True,text=True).stdout.splitlines():
        p=l.split(" ",2)
        if len(p)==3: d[int(p[0],16)]=p[2]
    syms[lib]=d
for l in open(sys.argv[1]):
    m=re.match(r"(\s*[0-9.]+ ms\s+\d+\s+[0-9.]+ us)\s+([0-9a-f]+) (\S+) (.*?) (ctx=\d+ grid=.*)",l)
    s=re.match(r"SEQ ([0-9a-f]+) (\S+) (grid=\d+)",l)
    if s:
        load(s.group(2)); n=syms[s.group(2)].get(int(s.group(1),16),"?"); n=re.sub(r"\(.*","",n)
        print("SEQ", n[:100], s.group(3)); continue
    if not m: print(l.rstrip()); continue
    lib=m.group(3); load(lib); n=syms[lib].get(int(m.group(2),16), m.group(4))
    n=re.sub(r"\(.*","",n)
    print(m.group(1), os.path.basename(lib)[:14], n[:90], m.group(5))
