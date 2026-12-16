# Kepler (sm_35/37) control-word patcher: edits only the 7 ctrl bytes of each 64-byte bundle, never instructions.
# Rule "unpair": ptxas's dual-issue marker 0x04 on slot k is replaced by 0x20 (single issue, no stall) when both slot k
# and k+1 are plain integer ALU ops (LOP/IADD/PRMT/SHF/...). Usage: ctrlpatch.py in.cubin out.cubin [kernel-regex]
import sys, re, struct, subprocess
src, dst = sys.argv[1], sys.argv[2]
kre = re.compile(sys.argv[3]) if len(sys.argv) > 3 else None
INT = {'LOP', 'LOP32I', 'IADD', 'IADD32I', 'ISUB', 'PRMT', 'SHF', 'SHR', 'SHL', 'BFE', 'BFI', 'ISCADD', 'IMNMX', 'SEL', 'MOV', 'MOV32I'}
b = bytearray(open(src, 'rb').read())
# ELF64 section headers
shoff, = struct.unpack_from('<Q', b, 0x28); shentsize, shnum, shstrndx = struct.unpack_from('<HHH', b, 0x3a)
def sh(i): return struct.unpack_from('<IIQQQQIIQQ', b, shoff + i * shentsize)
stroff = sh(shstrndx)[4]
def nm(o): e = b.index(0, stroff + o); return b[stroff + o:e].decode()
text = {}
for i in range(shnum):
    s = sh(i); n = nm(s[0])
    if n.startswith('.text.'): text[n[6:]] = (s[4], s[5])
# mnemonics per kernel from cuobjdump
sass = subprocess.run(['cuobjdump', '-sass', src], capture_output=True, text=True).stdout
ops, cur = {}, None
for ln in sass.split('\n'):
    m = re.match(r'\s+Function : (\S+)', ln)
    if m: cur = m.group(1); ops[cur] = {}; continue
    m = re.match(r'\s+/\*([0-9a-f]{4,})\*/\s+(@!?P\d\s+)?([A-Z0-9_]+)', ln)
    if m and cur: ops[cur][int(m.group(1), 16)] = m.group(3)
tot = kern = 0
for k, (off, size) in text.items():
    if kre and not kre.search(k): continue
    om = ops.get(k, {}); n = 0
    for bo in range(0, size, 64):
        cw, = struct.unpack_from('<Q', b, off + bo)
        c = [(cw >> (2 + 8 * j)) & 0xff for j in range(7)]
        for j in range(6):
            if c[j] == 0x04 and om.get(bo + 8 + 8 * j) in INT and om.get(bo + 16 + 8 * j) in INT:
                c[j] = 0x20; n += 1
        if n:
            for j in range(7): cw = (cw & ~(0xff << (2 + 8 * j))) | (c[j] << (2 + 8 * j))
            struct.pack_into('<Q', b, off + bo, cw)
    if n: kern += 1; tot += n
open(dst, 'wb').write(b)
print('kernels patched %d, int-int pairs split %d' % (kern, tot), file=sys.stderr)
