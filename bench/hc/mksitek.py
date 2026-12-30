# siteb.cu: production kepler_hc_site_q8r against variants, <NC, MINB, BIAS>. usage: mksiteb.py kepler-gemv.cu siteadr.cu out.cu NC
# BIAS: byte -> float 32768 + u with one PRMT, the offset 32896*sum(x) is taken off once per row (sum(x) stays in a register)
import sys
src=open(sys.argv[1]).read(); drv=open(sys.argv[2]).read(); NC=int(sys.argv[4])
a=src.index('template <int NC, int MINB, bool ROUTER = false>\nstatic __global__ void __launch_bounds__(512, MINB) kepler_hc_site_q8r'); e=src.index('static void kg_hc_site_launch(',a)
k=src[a:e]
r=k.index('    if constexpr (ROUTER) {\n        // phase 3'); r2=k.index('    __syncthreads();\n    if (tid == 0) {\n        __threadfence();\n        if (atomicAdd(ctr + 3',r); k=k[:r]+k[r2:]
k=k.replace('            if constexpr (ROUTER) {\n                ctr[5] = 0;\n                ctr[6] = 0;\n            }\n','')
k=k.replace('template <int NC, int MINB, bool ROUTER = false>','template <int NC, int MINB, bool BIAS>').replace('kepler_hc_site_q8r','hc_site_b')
def rep(a,b,n=1):
    global k; assert k.count(a)==n,(k.count(a),a); k=k.replace(a,b)
rep('kg_i8x4_to_f4(ws[i], f0','kb<BIAS>(ws[i], f0'); rep('kg_i8x4_to_f4(w[i], f0','kb<BIAS>(w[i], f0')
rep('s[c] = 0.0f;','s[c] = BIAS ? off[c] : 0.0f;'); rep('s[h][c] = 0.0f;','s[h][c] = BIAS ? off[c] : 0.0f;')
CNT='''        const int nit = (ngroups - bi + (int) gridDim.x - 1)/(int) gridDim.x;
        for (int it = 0; it < nit; ++it) {
            const int g = bi + it*(int) gridDim.x;
'''
off='''        float off[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            off[c] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) off[c] += (xv[c][i].x + xv[c][i].y) + (xv[c][i].z + xv[c][i].w);
            off[c] *= -32896.0f;
        }
'''
rep('        int buf = 0;\n        for (int g = bi; g < ngroups; g += gridDim.x) {\n',off+'        int buf = 0;\n        for (int g = bi; g < ngroups; g += gridDim.x) {\n'); rep('        float4 xv[NC][4];\n#pragma unroll\n        for (int c = 0; c < NC; ++c) {\n            const float4 * xp = (const float4 *) (a.xn +','        const float * xnp = a.xn + (BIAS ? *(const volatile int *) &zero : 0); // __ldg counts as constant memory: without this nvcc may move the loads above the wait\n        float4 xv[NC][4];\n#pragma unroll\n        for (int c = 0; c < NC; ++c) {\n            const float4 * xp = (const float4 *) (xnp +'); rep('    const bool up = lane & 8;\n',off+'    const bool up = lane & 8;\n')
rep('        if (tid == 0) {\n            kg_grid_wait(ctr + 1, NC);\n        }\n','        if (tid == 0) {\n            kg_grid_wait(ctr + 1, NC);\n            *(volatile int *) &zero = 0;\n        }\n')
rep('    __shared__ float4 sx[NC][64];\n','    __shared__ float4 sx[NC][64];\n    __shared__ int zero;\n')
kb='''template <bool B> static __device__ __forceinline__ void kb(const uint32_t w, float & f0, float & f1, float & f2, float & f3) {
    if (!B) { kg_i8x4_to_f4(w, f0, f1, f2, f3); return; }
    const uint32_t u = w ^ 0x80808080u;
    f0 = __uint_as_float(__byte_perm(u, 0x47000000u, 0x7404u)); f1 = __uint_as_float(__byte_perm(u, 0x47000000u, 0x7414u));
    f2 = __uint_as_float(__byte_perm(u, 0x47000000u, 0x7424u)); f3 = __uint_as_float(__byte_perm(u, 0x47000000u, 0x7434u));
}
'''
head=drv[:drv.index('template <int NC>\nstatic __global__ void __launch_bounds__(512, 2) old_hc_site')]
tail=drv[drv.index('static constexpr int N = 2048, NT = 16, NC = 2;'):].replace('NC = 2;','NC = %d;'%NC)
if NC>2:
    a=tail.index('    if (g.k37) kepler_gemv_q8r_t2<'); b=tail.index('\n',a)
    tail=tail[:a]+'    kepler_gemv_q8r_t2<16, 4, 2, 1, NC, %s, false, true><<<(g.k37 ? 2 : 1)*g.nsm, 512>>>(a);'%('true' if NC==3 else 'false')+tail[b:]
x='bad += memcmp(r[d].data(), o.data(), N*NC*4) != 0;'; assert x in tail
tail=tail.replace(x,'for (int j = 0; j < N*NC; ++j) { err = std::max(err, (double) fabsf(r[d][j] - o[j])); big = std::max(big, (double) fabsf(o[j])); }').replace('    int bad = 0;','    double err = 0, big = 0; int bad = 0;',1)
tail=tail.replace('different outputs %d\\n", nm, w, c - z, bad)','max diff of pre %.1e of %.1e, post differs %d\\n", nm, w, c - z, err, big, bad)')
tail=tail.replace('int d, int i, int occ)','int d, int i, int occ, int bs = 512)').replace('K<<<occ*g.nsm, 512>>>(a);','K<<<occ*g.nsm, bs>>>(a);')
a=tail.index('    for (int r = 0; r < 3; ++r) {\n        rep3("site, before"')
occ='2' if NC==2 else 'G[d].k37 ? 2 : 1'; M=2 if NC==2 else 1
V=[('prod','kepler_hc_site_q8r<NC, %d>'%M,occ,512),('1024, 1 / 1 per SMX','hc_site_k<NC, 1>','1',1024),('1024, 1 / 2 per SMX','hc_site_k<NC, 1>','G[d].k37 ? 2 : 1',1024),('1024, 1 row','hc_site_k<NC, 1, 1>','G[d].k37 ? 2 : 1',1024),('1024, 4 rows','hc_site_k<NC, 1, 4>','G[d].k37 ? 2 : 1',1024)]
body=''.join('        rep3("%s", [](int d, int i) { site(%s, d, i, %s, %d); });\n'%v for v in V)
tail=tail[:a]+'    for (int r = 0; r < 3; ++r) {\n'+body+'    }\n}\n'
open(sys.argv[3],'w').write(head+open('hc_site_k.cuh').read()+tail)
