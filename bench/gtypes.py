import struct, sys
f=open(sys.argv[1],'rb'); pat=sys.argv[2]
r=lambda fmt: struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
s=lambda: f.read(r('Q')).decode(errors='replace')
SZ={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def val(t):
    if t==8: return s()
    if t==9:
        et=r('I'); n=r('Q')
        if et in SZ: f.seek(SZ[et]*n,1); return
        for _ in range(n): val(et)
        return
    f.seek(SZ[t],1)
f.read(4); r('I'); nt=r('Q'); nk=r('Q')
for _ in range(nk): s(); val(r('I'))
for _ in range(nt):
    n=s(); d=[r('Q') for _ in range(r('I'))]; t=r('I'); r('Q')
    if pat in n: print(n,d,'type',t)
