s = open('/tmp/lk-review/bench/idxdec.cu').read()
i = s.index('// shape of lightning_indexer_kernel_vec')
new = r'''// The same with the keys loaded AH groups of KB ahead (raw half values, 2 registers per key)
template <int T, int KB, int WB, int MB, int AH>
__global__ void __launch_bounds__(32*WB, MB) idx_ah(const float * Q, const half * K, const float * W, const half * M, float * dst, int nt, int nk, int KV) {
    constexpr int NS = T*KB*NH; static_assert(NS == 32, "one value per lane");
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float4 q[T][NH];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int h = 0; h < NH; ++h) q[t][h] = __ldg((const float4 *) (Q + (size_t) (min(t, nt - 1)*NH + h)*D) + lane);
    const int h = lane % NH, t = min(lane/NH % T, nt - 1), k = lane/(NH*T);
    const bool live = h == 0 && lane/NH % T < nt;
    const float wt = __ldg(W + t*NH + h);
    const int k0 = (blockIdx.x*WB + w)*KV, k9 = min(k0 + KV, nk);
    if (k0 >= nk) return;
    const uint2 * p = (const uint2 *) (K + (size_t) k0*D) + lane;
    const half * m = M + (size_t) t*nk; float * d = dst + (size_t) t*nk;
    uint2 r[AH][KB]; half mr[AH];
#pragma unroll
    for (int a = 0; a < AH; ++a) {
#pragma unroll
        for (int j = 0; j < KB; ++j) r[a][j] = __ldg(p + (size_t) min(a*KB + j, nk - 1 - k0)*(D/4));
        mr[a] = __ldg(m + min(k0 + a*KB + k, nk - 1));
    }
    for (int kk = k0; kk < k9; kk += KB) {
        uint2 c[KB]; float s[NS];
        const half mc = mr[0];
#pragma unroll
        for (int j = 0; j < KB; ++j) c[j] = r[0][j];
#pragma unroll
        for (int a = 0; a + 1 < AH; ++a) {
#pragma unroll
            for (int j = 0; j < KB; ++j) r[a][j] = r[a + 1][j];
            mr[a] = mr[a + 1];
        }
        const int kn = kk + AH*KB;
        if (kn < k9) {
#pragma unroll
            for (int j = 0; j < KB; ++j) r[AH - 1][j] = __ldg(p + (size_t) (min(kn + j, nk - 1) - k0)*(D/4));
            mr[AH - 1] = __ldg(m + min(kn + k, nk - 1));
        }
#pragma unroll
        for (int j = 0; j < KB; ++j) {
            half2 a, b; *(uint32_t *) &a = c[j].x; *(uint32_t *) &b = c[j].y;
            const float2 fa = __half22float2(a), fb = __half22float2(b);
#pragma unroll
            for (int a = 0; a < T; ++a)
#pragma unroll
                for (int b = 0; b < NH; ++b) s[(j*T + a)*NH + b] = q[a][b].x*fa.x + q[a][b].y*fa.y + q[a][b].z*fb.x + q[a][b].w*fb.y;
        }
        scatter<16>(s, lane);
        float v = fmaxf(s[0], 0.f)*wt;
        v += __shfl_xor(v, 1); v += __shfl_xor(v, 2);
        if (live && kk + k < nk) d[kk + k] = v + __half2float(mc);
    }
}
// reads only: the floor for the loads
template <int WB, int MB>
__global__ void __launch_bounds__(32*WB, MB) idx_load(const float * Q, const half * K, const float * W, const half * M, float * dst, int nt, int nk, int KV) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int k0 = (blockIdx.x*WB + w)*KV, k9 = min(k0 + KV, nk); uint32_t s = 0;
    for (int kk = k0; kk < k9; kk += 4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { const uint2 r = __ldg((const uint2 *) (K + (size_t) min(kk + j, nk - 1)*D) + lane); s += r.x ^ r.y; }
    }
    if (s == 0x12345678) dst[0] = 1;
}

'''
s = s[:i] + new + s[i:]
a = s.index('    N(1, 8, 8, 32, 3);'); b = s.index('    return 0;', a)
runs = '''    N(2, 4, 4, 32, 6); N(2, 4, 4, 16, 6);
#define A(T, KB, WB, KV, MB, AH) if (nt <= T) RUN("ahead " #AH " tokens " #T " warps " #WB " range " #KV " blocks " #MB, [&](auto... x) { idx_ah<T, KB, WB, MB, AH><<<(nk + WB*KV - 1)/(WB*KV), 32*WB>>>(x..., KV); })
#define L(WB, KV, MB) RUN("loads only warps " #WB " range " #KV " blocks " #MB, [&](auto... x) { idx_load<WB, MB><<<(nk + WB*KV - 1)/(WB*KV), 32*WB>>>(x..., KV); })
    A(2, 4, 4, 32, 6, 1); A(2, 4, 4, 16, 6, 1); A(2, 4, 4, 64, 6, 1); A(2, 4, 4, 32, 5, 1); A(2, 4, 4, 32, 4, 1); A(2, 4, 8, 32, 3, 1); A(2, 4, 8, 32, 2, 1);
    A(2, 4, 4, 32, 6, 2); A(2, 4, 4, 32, 5, 2); A(2, 4, 4, 32, 4, 2); A(2, 4, 8, 32, 2, 2);
    A(1, 8, 4, 32, 6, 1); A(1, 8, 4, 32, 4, 1);
    L(4, 32, 6); L(4, 32, 16); L(8, 32, 8);
'''
s = s[:a] + runs + s[b:]
s = s.replace('__launch_bounds__(32*WB, MB) idx_dec', '__launch_bounds__(32*WB, MB) idx_dec')
open('idxah.cu', 'w').write(s)
