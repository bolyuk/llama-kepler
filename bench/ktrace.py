# takes the table kernels out of kepler-kvtier.cu: ktrace.py <kepler-kvtier.cu> <out.cu> [fix]
import sys, os
s = open(sys.argv[1]).read()
a = s.index('static __device__ __forceinline__ int kt_mod('); b = s.index('// The buffer holds K and V of the layers')
k = s[a:b]
c = s.index('// Decode write-allocate'); k += s[c:s.index('template <typename idx_t>\nstatic void kt_set_rows', c)]
if len(sys.argv) > 3:
    old = '''        if (tc < 0) {
            out_bu = u;
            return s + w;
        }
        const uint32_t ts = u & KT_TS_MASK;
        if (ts == now) { continue; }
'''
    assert old in k
    k = k.replace(old, '''        const uint32_t ts = u & KT_TS_MASK;
        if (ts == now) { continue; }
        if (tc < 0) {
            out_bu = u;
            return s + w;
        }
''')
open(sys.argv[2], 'w').write(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ktrace_main.cu")).read().replace('//KERNELS', k))
