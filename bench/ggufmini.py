#!/usr/bin/env python3
# Minimal pure-python GGUF reader/writer (no numpy): parse header, keep raw KV spans, subset tensors.
import struct, sys, json
SCAL = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}
class R:
    def __init__(s, f): s.f=f
    def u32(s): return struct.unpack('<I', s.f.read(4))[0]
    def u64(s): return struct.unpack('<Q', s.f.read(8))[0]
    def str(s): n=s.u64(); return s.f.read(n).decode('utf-8','replace')
    def val(s, t):
        if t in SCAL: fmt=SCAL[t]; return struct.unpack(fmt, s.f.read(struct.calcsize(fmt)))[0]
        if t==8: return s.str()
        if t==9:
            et=s.u32(); n=s.u64()
            if et in SCAL:
                sz=struct.calcsize(SCAL[et]); raw=s.f.read(sz*n)
                return ('arr', et, n, list(struct.unpack('<'+SCAL[et][1]*n, raw)) if n<=4096 else None)
            return ('arr', et, n, [s.val(et) for _ in range(n)] if n<=16 else [s.val(et) for _ in range(n)][:0])
        raise ValueError(t)
def parse(path):
    f=open(path,'rb'); r=R(f)
    assert f.read(4)==b'GGUF'; ver=r.u32(); nt=r.u64(); nkv=r.u64()
    kvs=[]
    for _ in range(nkv):
        st=f.tell(); k=r.str(); t=r.u32(); v=r.val(t); kvs.append((k,t,v,st,f.tell()))
    tens=[]
    for _ in range(nt):
        n=r.str(); nd=r.u32(); dims=[r.u64() for _ in range(nd)]; t=r.u32(); off=r.u64(); tens.append([n,dims,t,off])
    hdr_end=f.tell()
    align=next((v for k,t,v,a,b in kvs if k=='general.alignment'), 32)
    data0=(hdr_end+align-1)//align*align
    return dict(ver=ver,kvs=kvs,tens=tens,hdr_end=hdr_end,align=align,data0=data0,f=f)
if __name__=='__main__':
    g=parse(sys.argv[1])
    print('ver',g['ver'],'n_tensors',len(g['tens']),'data0',g['data0'],'align',g['align'])
    for k,t,v,a,b in g['kvs']:
        if k.startswith('tokenizer.ggml.') and t==9: print(k,'array',v[1],v[2]); continue
        print(k, t, v if not (isinstance(v,tuple)) else ('arr',v[1],v[2], (v[3][:50] if v[3] else '')))
