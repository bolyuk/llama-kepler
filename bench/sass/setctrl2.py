# selective dual-issue: inside loop [label .. BRA label], pair (i, i+1) only if allowed by RULE, never across a
# 7-instruction ctrl group, never with memory/control ops (they keep their original ctrl). Others get 0x20 (no stall).
import sys, re
src, dst, label, rule = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
F = ('FFMA', 'FMUL', 'FADD', 'FMUL32I', 'FADD32I', 'FFMA32I')
I = ('LOP', 'LOP32I', 'IADD', 'IADD32I', 'ISUB', 'PRMT', 'SHF', 'SHR', 'SHL', 'BFE', 'BFI', 'ISCADD', 'IMNMX', 'SEL', 'MOV', 'MOV32I')
def cls(body):
    op = re.sub(r'^@!?P\d\s+', '', body.strip()).split()[0].split('.')[0]
    return 'F' if op in F else 'I' if op in I else 'M'
ok = {'nointint': {('F','F'), ('I','F'), ('F','I')}, 'mixonly': {('I','F'), ('F','I')}, 'ffonly': {('F','F')}, 'none': set(),
      'all': {('F','F'), ('I','F'), ('F','I'), ('I','I')}}[rule]
lines = open(src).read().split('\n')
rx = re.compile(r'^([-A-Z]:[-A-Z]:[-A-Z]:[-A-Z]:\d\d)(\s+)(.*)$')
idx, gi, inside, loop = {}, 0, False, []
for n, ln in enumerate(lines):
    if ln.strip() == label + ':': inside = True; continue
    m = rx.match(ln)
    if not m: continue
    idx[n] = gi; gi += 1
    if inside:
        b = m.group(3)
        if 'BRA ' + label in b: inside = False; continue
        loop.append(n)
new = {}
k = 0
while k < len(loop):
    n = loop[k]; b = rx.match(lines[n]).group(3); c = cls(b)
    if c == 'M' or 'ISETP' in b: k += 1; continue
    if k + 1 < len(loop) and loop[k+1] == n + 1 and idx[n] % 7 != 6:
        b2 = rx.match(lines[n+1]).group(3); c2 = cls(b2)
        if c2 != 'M' and (c, c2) in ok:
            new[n] = '-:-:D:-:04'; new[n+1] = '-:-:-:-:00'; k += 2; continue
    new[n] = '-:-:-:-:00'; k += 1
for n, cstr in new.items():
    m = rx.match(lines[n]); lines[n] = cstr + m.group(2) + m.group(3)
open(dst, 'w').write('\n'.join(lines)); print('rule', rule, 'rewrote', len(new), file=sys.stderr)
