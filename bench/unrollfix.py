# nvcc <= 12.6 drops "#pragma unroll" right behind a discarded last branch of an if constexpr (upstream #36042): put "(void) 0;" in between
# unrollfix.py [--apply] files...
import re, sys
apply = sys.argv[1] == '--apply'; files = sys.argv[1 + apply:]
def blank(s): # comments, strings and preprocessor lines to spaces, same length
    s = re.sub(r'//[^\n]*|/\*.*?\*/', lambda m: re.sub(r'[^\n]', ' ', m[0]), s, flags=re.S)
    return re.sub(r'"(\\.|[^"\\\n])*"', lambda m: '"' + ' ' * (len(m[0]) - 2) + '"', s)
def match_back(t, i, o, c): # t[i] == c -> index of its opening o
    d = 0
    while i >= 0:
        if t[i] == c: d += 1
        elif t[i] == o:
            d -= 1
            if d == 0: return i
        i -= 1
    return -1
def head(t, e): # t[e] = last char of a branch; returns True if the chain ending there is an if constexpr
    if t[e] == '}': b = match_back(t, e, '{', '}')
    else: # single statement: back to the end of the condition or an else
        b = max(t.rfind(';', 0, e), t.rfind('{', 0, e), t.rfind('}', 0, e)) + 1
        m = re.match(r'\s*(else\s+)?if\s+constexpr\s*\(', t[b:e])
        return bool(m)
    k = b - 1
    while k >= 0 and t[k].isspace(): k -= 1
    if k < 0: return False
    if t[k] == ')':
        p = match_back(t, k, '(', ')'); w = t[max(0, p - 80):p].rstrip()
        return bool(re.search(r'\bif\s+constexpr$', w))
    if re.search(r'\belse$', t[max(0, k - 10):k + 1]):
        q = k - 4
        while q >= 0 and t[q].isspace(): q -= 1
        return t[q] == '}' and head(t, q)
    return False
n = 0
for f in files:
    s = open(f).read(); t = blank(s); ins = []
    for m in re.finditer(r'^[ \t]*#pragma (GCC )?unroll\b.*$', t, flags=re.M):
        e = m.start() - 1
        while e >= 0 and t[e].isspace(): e -= 1
        # lines of the preprocessor in between (#if, #endif) are not looked through
        if e > 0 and t[e] in '};' and head(t, e): ins.append((e + 1, m.start()))
    for e, p in reversed(ins):
        nxt = s[p:].split('\n', 2)[1]; ind = re.match(r'\s*', nxt)[0]
        ls = s.rfind('\n', 0, p) + 1
        s = s[:ls] + ind + "(void) 0; // nvcc <= 12.6 drops the unroll right behind a discarded if constexpr branch\n" + s[ls:]
    for e, _ in ins: print(f"{f}:{t.count(chr(10), 0, e) + 1}")
    n += len(ins)
    if apply and ins: open(f, 'w').write(s)
print(n, "places")
