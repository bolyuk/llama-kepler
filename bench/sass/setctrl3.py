# minimal edit of ptxas ctrl inside the whole kernel (or loop label): un-pair dual-issued int+int pairs only.
# mode 'unpair': D-pair (I,I) -> first gets stall 0 no-dual; mode 'unpair+pairIF': also pair adjacent single I/F mixes.
import sys, re
src, dst, mode = sys.argv[1], sys.argv[2], sys.argv[3]
F = ('FFMA', 'FMUL', 'FADD', 'FMUL32I', 'FADD32I', 'FFMA32I')
I = ('LOP', 'LOP32I', 'IADD', 'IADD32I', 'ISUB', 'PRMT', 'SHF', 'SHR', 'SHL', 'BFE', 'BFI', 'ISCADD', 'IMNMX', 'SEL', 'MOV', 'MOV32I', 'IMAD', 'XMAD')
def cls(body):
    op = re.sub(r'^@!?P\d\s+', '', body.strip()).split()[0].split('.')[0]
    return 'F' if op in F else 'I' if op in I else 'M'
rx = re.compile(r'^([-A-Z]:[-A-Z]:[-A-Z]:[-A-Z]:\d\d)(\s+)(.*)$')
lines = open(src).read().split('\n')
ins = [n for n, l in enumerate(lines) if rx.match(l)]
gpos = {n: i % 7 for i, n in enumerate(ins)}
changed = 0
i = 0
while i < len(ins) - 1:
    n, n2 = ins[i], ins[i+1]
    c1, b1 = rx.match(lines[n]).group(1), rx.match(lines[n]).group(3)
    b2 = rx.match(lines[n2]).group(3)
    k1, k2 = cls(b1), cls(b2)
    if c1[4] == 'D':
        if k1 == 'I' and k2 == 'I' and n2 == n + 1:
            lines[n] = '-:-:-:-:00' + rx.match(lines[n]).group(2) + b1; changed += 1
        i += 2; continue
    i += 1
open(dst, 'w').write('\n'.join(lines)); print('unpaired', changed, file=sys.stderr)
