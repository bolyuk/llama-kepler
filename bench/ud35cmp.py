# compare gate/up expert bytes of v3.1 vs v3.5 (same types) in the unsloth repo, by ranges
import struct,urllib.request,re
import importlib.util
def rng(u,a,b):
    r=urllib.request.Request(u,headers={'Range':f'bytes={a}-{b}','User-Agent':'curl/8'}); return urllib.request.urlopen(r,timeout=120).read()
def hdr(u):
    d=rng(u,0,41943039); p=4
    def g(f):
        nonlocal p
        v=struct.unpack_from('<'+f,d,p)[0]; p+=struct.calcsize('<'+f); return v
    def s():
        nonlocal p
        n=g('Q'); v=d[p:p+n]; p+=n; return v.decode('utf8','replace')
    F={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    def val(t):
        nonlocal p
        if t==8: return s()
        if t==9:
            e=g('I');n=g('Q')
            if e in F: p+=n*struct.calcsize(F[e]); return
            for _ in range(n): val(e)
            return
        return g(F[t])
    g('I'); nt=g('Q'); nk=g('Q')
    for _ in range(nk): s(); val(g('I'))
    T={}
    for _ in range(nt):
        n=s(); dim=[g('Q') for _ in range(g('I'))]; t=g('I'); T[n]=(t,dim,g('Q'))
    return T,(p+31)//32*32
B='https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/'
S={8:(32,34),12:(256,144),13:(256,176),23:(256,136),21:(256,110)}
for q in ('Q3_K_XL','Q4_K_XL'):
    f=f'/UD-{q}/Qwen4-35B-A3B-UD-{q}-00001-of-00002.gguf'
    a,ba=hdr(B+'ea92ea1cc0'+f); b,bb=hdr(B+'main'+f)
    print(q,'type changes:',[(n,a[n][0],b[n][0]) for n in a if n in b and a[n][0]!=b[n][0]][:60], 'names',set(a)^set(b))
    for n in ('blk.5.ffn_gate_exps.weight','blk.5.ffn_down_exps.weight','blk.30.ffn_up_exps.weight','blk.30.ffn_down_exps.weight','blk.5.ssm_out.weight','output.weight'):
        if a[n][0]!=b[n][0] or a[n][0] not in S: print('  ',n,a[n][0],b[n][0]); continue
        bs=S[a[n][0]][1]; L=bs*4096
        x=rng(B+'ea92ea1cc0'+f,ba+a[n][2],ba+a[n][2]+L-1); y=rng(B+'main'+f,bb+b[n][2],bb+b[n][2]+L-1)
        same=sum(x[i:i+bs]==y[i:i+bs] for i in range(0,L,bs)); print('  ',n,'type',a[n][0],f'identical blocks {same}/4096')
