# kernels that differ between two builds: sasscmp.py base.txt new.txt (output of cuobjdump -sass file.cu.o; the whole library takes > 10 min).
# Moved source lines change one constant (__LINE__ of an abort) in many kernels: same instr count, no real difference
import re, sys, subprocess
def load(f):
    d = {}; arch = name = None; cur = []
    for l in open(f, errors='replace'):
        if l.startswith('arch ='): arch = l.split('=')[1].strip()
        m = re.search(r'Function : (\S+)', l)
        if m: name = (arch, m[1]); cur = d.setdefault(name, []); cur.clear(); continue
        m = re.match(r'\s*/\*[0-9a-f]{4,}\*/\s+(.*?);', l)
        if m and name: cur.append(m[1])
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
op = lambda v, r: sum(1 for x in v if re.search(r, x))
ch = [k for k in a if k in b and a[k] != b[k]]
print(len(a), "kernels before,", len(b), "after,", len(ch), "changed, only before", len(set(a) - set(b)), "only after", len(set(b) - set(a)))
names = subprocess.run(['c++filt'], input='\n'.join(k[1] for k in ch), capture_output=True, text=True).stdout.split('\n')
for k, n in sorted(zip(ch, names), key=lambda x: x[1]):
    x, y = a[k], b[k]
    print(f"{n[:150]} | instr {len(x)} -> {len(y)} | branches {op(x, r'BRA')} -> {op(y, r'BRA')} | local {op(x, r'(LDL|STL)')} -> {op(y, r'(LDL|STL)')}")
