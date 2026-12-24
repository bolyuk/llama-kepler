# flipbits.py <gguf> <tensor> <n>: flip the lowest bit of n random code nibbles of a K-quant tensor in place (run it twice with the same arguments to undo)
import struct,sys,random
f=open(sys.argv[1],'r+b'); name=sys.argv[2].encode(); n=int(sys.argv[3])
rd=lambda fmt: struct.unpack('<'+fmt,f.read(struct.calcsize(fmt)))[0]
assert f.read(4)==b'GGUF'; ver=rd('I'); nt=rd('Q'); nk=rd('Q'); align=32
SZ={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def val(t):
    if t==8: return f.read(rd('Q'))
    if t==9:
        et=rd('I'); c=rd('Q')
        if et in SZ: f.seek(SZ[et]*c,1); return None
        for _ in range(c): val(et)
        return None
    b=f.read(SZ[t]); return struct.unpack('<I',b)[0] if t==4 else None
for _ in range(nk):
    k=f.read(rd('Q')); v=val(rd('I'))
    if k==b'general.alignment': align=v
hit=None
for _ in range(nt):
    k=f.read(rd('Q')); d=[rd('Q') for _ in range(rd('I'))]; ty=rd('I'); off=rd('Q')
    if k==name: hit=(d,ty,off)
base=(f.tell()+align-1)//align*align; d,ty,off=hit
BB,Q0={12:(144,16),14:(176,48),23:(136,8),30:(0,0)}[ty] if ty!=13 else (176,48)
ne=1
for x in d: ne*=x
print(sys.argv[2],d,'type',ty,'blocks',ne//256)
rng=random.Random(1)
for _ in range(n):
    p=base+off+rng.randrange(ne//256)*BB+Q0+rng.randrange(128)
    f.seek(p); b=f.read(1)[0]; f.seek(p); f.write(bytes([b^(1 if rng.random()<.5 else 16)]))
