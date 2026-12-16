# per-kernel stats of ptxas ctrl: instructions, int-int dual pairs, all dual pairs, class mix
import sys, re, struct, subprocess, collections
src = sys.argv[1]; kre = re.compile(sys.argv[2])
INT = {'LOP', 'LOP32I', 'IADD', 'IADD32I', 'ISUB', 'PRMT', 'SHF', 'SHR', 'SHL', 'BFE', 'BFI', 'ISCADD', 'IMNMX', 'SEL', 'MOV', 'MOV32I'}
b = open(src, 'rb').read()
shoff, = struct.unpack_from('<Q', b, 0x28); shentsize, shnum, shstrndx = struct.unpack_from('<HHH', b, 0x3a)
def sh(i): return struct.unpack_from('<IIQQQQIIQQ', b, shoff + i * shentsize)
stroff = sh(shstrndx)[4]
def nm(o): e = b.index(0, stroff + o); return b[stroff + o:e].decode()
text = {nm(sh(i)[0])[6:]: (sh(i)[4], sh(i)[5]) for i in range(shnum) if nm(sh(i)[0]).startswith('.text.')}
sass = subprocess.run(['cuobjdump', '-sass', src], capture_output=True, text=True).stdout
ops, cur = {}, None
for ln in sass.split('\n'):
    m = re.match(r'\s+Function : (\S+)', ln)
    if m: cur = m.group(1); ops[cur] = {}; continue
    m = re.match(r'\s+/\*([0-9a-f]{4,})\*/\s+(@!?P\d\s+)?([A-Z0-9_]+)', ln)
    if m and cur: ops[cur][int(m.group(1), 16)] = m.group(3)
dem = lambda s: subprocess.run(['cu++filt', s], capture_output=True, text=True).stdout.strip()
for k, (off, size) in text.items():
    if not kre.search(k): continue
    om = ops[k]; ii = dd = d = 0; mix = collections.Counter(om.values())
    for bo in range(0, size, 64):
        cw, = struct.unpack_from('<Q', b, off + bo)
        for j in range(6):
            c = (cw >> (2 + 8 * j)) & 0xff
            if c == 0x04:
                d += 1
                if om.get(bo + 8 + 8 * j) in INT and om.get(bo + 16 + 8 * j) in INT: ii += 1
    top = ' '.join('%s:%d' % kv for kv in mix.most_common(7))
    print('%-70s ins %5d dual %4d int-int %4d | %s' % (dem(k)[:70], len(om), d, ii, top))
