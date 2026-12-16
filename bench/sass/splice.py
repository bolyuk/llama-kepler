# replace each original cubin (verbatim, same length) inside a .so with its patched twin: splice.py so out pairs...
import sys
so = bytearray(open(sys.argv[1], 'rb').read())
for i in range(3, len(sys.argv), 2):
    a, b = open(sys.argv[i], 'rb').read(), open(sys.argv[i + 1], 'rb').read()
    assert len(a) == len(b); assert so.count(a) == 1, sys.argv[i]
    p = so.index(a); so[p:p + len(a)] = b; print('spliced', sys.argv[i], 'at', hex(p))
open(sys.argv[2], 'wb').write(so)
