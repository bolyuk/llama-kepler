p='/tmp/lk-src/ggml/src/ggml-cuda/top-k.cu'
s=open('/tmp/lk-work/tk/orig.cu').read()
def cut(s): 
    i=s.index('// Kepler: one block per row, the row\'s keys staged'); j=s.index('static void top_k_radix_cuda(')
    return s[i:j]
import re
f=re.search(r'static __device__ __forceinline__ uint32_t top_k_float_to_ordered.*?\n}\n',s,re.S).group(0)
new=s
# helper before the row function
anchor='// Kepler: one block per row, the row\'s keys staged'
helper='''// the 16 counters of the lanes summed over the warp: packed in pairs (16 bits each), then 4 + 2 + 1 words change lanes and two full steps
static __device__ __forceinline__ void top_k_sum_digits(const int * cnt, int * wsum, const int lane) {
    uint32_t c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        c[i] = (uint32_t) cnt[2*i] + ((uint32_t) cnt[2*i + 1] << 16);
    }
#pragma unroll
    for (int h = 4; h > 0; h >>= 1) {
        const bool up = lane & h;
#pragma unroll
        for (int i = 0; i < h; ++i) {
            const uint32_t a = c[i], b = c[i + h];
            c[i] = (up ? b : a) + __shfl_xor_sync(0xffffffff, up ? a : b, h, 32);
        }
    }
    uint32_t v = c[0];
    v += __shfl_xor_sync(0xffffffff, v,  8, 32);
    v += __shfl_xor_sync(0xffffffff, v, 16, 32);
    if (lane < 8) {
        wsum[2*lane + 0] = v & 0xFFFF;
        wsum[2*lane + 1] = v >> 16;
    }
}

'''
new=new.replace(anchor,helper+anchor,1)
def r(a,b,n):
    global new
    assert new.count(a)==n,(a[:60],new.count(a)); new=new.replace(a,b)
for w in ('wsum','st.wsum'):
    r('''#pragma unroll
        for (int b = 0; b < 16; ++b) {
            int v = cnt[b];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffff, v, off, warp_size);
            }
            if (lane == 0) {
                %s[warp][b] = v;
            }
        }
'''%w,'        top_k_sum_digits(cnt, %s[warp], lane);\n'%w,1)
    r('''                for (int w = 0; w < nwarps; ++w) {
                    total += %s[w][lane];'''%w,'''#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
                    total += %s[w][lane];'''%w,1)
open(p,'w').write(new)
h='#pragma once\n#include <cstdint>\n#include <algorithm>\nusing std::min; using std::max;\n'
open('tk.cuh','w').write(h+f+'namespace old {\n'+cut(s)+'}\nnamespace nw {\n'+helper+cut(new)+'}\n')
