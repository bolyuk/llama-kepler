// MoE q4_K GEMV microbench: 8 of 256 experts, [K x N] per expert. x of the lane's chunks lives in registers,
// a warp walks RPW rows. Compared with a plain read of the same 8 experts.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
#define NIB2F(t, k) __int_as_float(__byte_perm((t), 0x3F000000u, 0x7044u | ((k) << 8)))

__global__ void k_read(const uint8_t * W, const int * ids, size_t esz, float * out) {
    const uint4 * p = (const uint4 *) (W + (size_t) ids[blockIdx.y]*esz);
    uint32_t s = 0;
    for (size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x; i < esz/16; i += (size_t)gridDim.x*blockDim.x) { uint4 v = __ldg(p + i); s ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (s == 0x12345) out[0] = s;
}

// lane: block group g = lane / 8 (blocks g, g + 4, ...: NBL = nb/4 blocks per lane), chunk k = lane % 8 (16 qs bytes)
template <int NBL, int NW, int RPW, int MINB, bool NOCOMP = false, bool V2 = false>
__global__ void __launch_bounds__(NW*32, MINB) k_q4k(const uint8_t * W, const float * x, float * y, const int * ids, size_t esz, int N) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane >> 3, k = lane & 7, j = k >> 1, l0 = 16*(k & 1);
    const uint8_t * We = W + (size_t) ids[blockIdx.y]*esz;
    const int nb = 4*NBL;
    float4 xa[NBL][4], xb[NBL][4]; float sa[NBL], sb[NBL];
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = g + 4*i;
        const float4 * pa = (const float4 *) (x + 256*b + 64*j + l0), * pb = (const float4 *) (x + 256*b + 64*j + 32 + l0);
        sa[i] = sb[i] = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) { xa[i][t] = __ldg(pa + t); xb[i][t] = __ldg(pb + t);
            sa[i] += xa[i][t].x + xa[i][t].y + xa[i][t].z + xa[i][t].w; sb[i] += xb[i][t].x + xb[i][t].y + xb[i][t].z + xb[i][t].w; }
    }
    const int row0 = (blockIdx.x*NW + warp)*RPW;
    uint4 h[NBL], q[NBL];
    auto load = [&](int row) {
        const uint8_t * rp = We + (size_t) min(row, N - 1)*nb*144;
#pragma unroll
        for (int i = 0; i < NBL; ++i) { const uint4 * bp = (const uint4 *) (rp + (g + 4*i)*144); h[i] = __ldg(bp); q[i] = __ldg(bp + 1 + k); }
    };
    load(row0);
    for (int it = 0; it < RPW; ++it) {
        const int row = row0 + it;
        if (row >= N) break;
        uint4 hc[NBL], qc[NBL];
#pragma unroll
        for (int i = 0; i < NBL; ++i) { hc[i] = h[i]; qc[i] = q[i]; }
        if (it + 1 < RPW) load(row + 1);
        float acc = 0.f;
        if (NOCOMP) {
#pragma unroll
            for (int i = 0; i < NBL; ++i) acc += __uint_as_float((hc[i].x ^ qc[i].x ^ qc[i].y ^ qc[i].z ^ qc[i].w) & 0x3FFFFFFF) * sa[i];
        } else
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const float d = __half2float(__ushort_as_half((unsigned short) (hc[i].x & 0xFFFF)));
            const float dm = __half2float(__ushort_as_half((unsigned short) (hc[i].x >> 16)));
            float fsc1, fm1, fsc2, fm2;
            if (V2) {
                // sub-blocks j1 = 2j, j2 = 2j+1. j < 2: sc = s[sb] & 63, m = s[sb+4] & 63
                //                                 j >= 2: sc = (s[sb+4] & 15) | (s[sb-4] >> 6) << 4, m = (s[sb+4] >> 4) | (s[sb] >> 6) << 4
                // gather A = {s[sb1+4], s[sb2+4], s[sb1], s[sb2]} (j<2: sb in 0..3) or {s[sb1+4], s[sb2+4], s[sb1-4], s[sb2-4]} and
                // B = {s[sb1], s[sb2]} (j>=2: for the m high bits); selectors are lane constants
                const uint32_t s03 = hc[i].y, s47 = hc[i].z, s811 = hc[i].w;
                uint32_t sc, mn;
                if (j < 2) {
                    // bytes sb1 = 2j, sb2 = 2j+1 of s03 -> sc; of s47 -> m
                    const uint32_t sel = (2*j) | ((2*j + 1) << 4);
                    sc = __byte_perm(s03, 0, sel) & 0x3F3F;
                    mn = __byte_perm(s47, 0, sel) & 0x3F3F;
                } else {
                    const uint32_t sel = (2*j - 4) | ((2*j - 3) << 4); // byte index within s811 for sb+4, within s03/s47 for sb-4 / sb
                    const uint32_t t  = __byte_perm(s811, 0, sel);     // s[sb1+4], s[sb2+4]
                    const uint32_t lo = __byte_perm(s03, 0, sel);      // s[sb1-4], s[sb2-4]
                    const uint32_t hi = __byte_perm(s47, 0, sel);      // s[sb1],   s[sb2]
                    sc = (t & 0x0F0F) | ((lo >> 2) & 0x3030);
                    mn = ((t >> 4) & 0x0F0F) | ((hi >> 2) & 0x3030);
                }
                fsc1 = __int_as_float(0x4B000000u | (sc & 0xFF)) - 8388608.0f;
                fsc2 = __int_as_float(0x4B000000u | (sc >> 8))   - 8388608.0f;
                fm1  = __int_as_float(0x4B000000u | (mn & 0xFF)) - 8388608.0f;
                fm2  = __int_as_float(0x4B000000u | (mn >> 8))   - 8388608.0f;
            } else {
            const uint32_t s03 = hc[i].y, s47 = hc[i].z, s811 = hc[i].w;
            int sc1, m1, sc2, m2;
            const int j1 = 2*j, j2 = 2*j + 1;
            auto byte_ = [&](int n) -> int { return n < 4 ? (s03 >> (8*n)) & 0xFF : n < 8 ? (s47 >> (8*(n-4))) & 0xFF : (s811 >> (8*(n-8))) & 0xFF; };
            if (j1 < 4) { sc1 = byte_(j1) & 63; m1 = byte_(j1 + 4) & 63; } else { sc1 = (byte_(j1 + 4) & 0xF) | ((byte_(j1 - 4) >> 6) << 4); m1 = (byte_(j1 + 4) >> 4) | ((byte_(j1) >> 6) << 4); }
            if (j2 < 4) { sc2 = byte_(j2) & 63; m2 = byte_(j2 + 4) & 63; } else { sc2 = (byte_(j2 + 4) & 0xF) | ((byte_(j2 - 4) >> 6) << 4); m2 = (byte_(j2 + 4) >> 4) | ((byte_(j2) >> 6) << 4); }
            fsc1 = sc1; fsc2 = sc2; fm1 = m1; fm2 = m2;
            }
            const uint32_t w[4] = {qc[i].x, qc[i].y, qc[i].z, qc[i].w};
            float fa = 0.f, fb = 0.f;
            if (V2) {
                float pa[4], pb[4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint32_t lo = w[t] & 0x0F0F0F0Fu, hi = (w[t] >> 4) & 0x0F0F0F0Fu;
                    pa[t] = NIB2F(lo, 0)*xa[i][t].x; pa[t] = fmaf(NIB2F(lo, 1), xa[i][t].y, pa[t]);
                    pa[t] = fmaf(NIB2F(lo, 2), xa[i][t].z, pa[t]); pa[t] = fmaf(NIB2F(lo, 3), xa[i][t].w, pa[t]);
                    pb[t] = NIB2F(hi, 0)*xb[i][t].x; pb[t] = fmaf(NIB2F(hi, 1), xb[i][t].y, pb[t]);
                    pb[t] = fmaf(NIB2F(hi, 2), xb[i][t].z, pb[t]); pb[t] = fmaf(NIB2F(hi, 3), xb[i][t].w, pb[t]);
                }
                fa = (pa[0] + pa[1]) + (pa[2] + pa[3]); fb = (pb[0] + pb[1]) + (pb[2] + pb[3]);
            } else
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t lo = w[t] & 0x0F0F0F0Fu, hi = (w[t] >> 4) & 0x0F0F0F0Fu;
                fa = fmaf(NIB2F(lo, 0), xa[i][t].x, fa); fa = fmaf(NIB2F(lo, 1), xa[i][t].y, fa);
                fa = fmaf(NIB2F(lo, 2), xa[i][t].z, fa); fa = fmaf(NIB2F(lo, 3), xa[i][t].w, fa);
                fb = fmaf(NIB2F(hi, 0), xb[i][t].x, fb); fb = fmaf(NIB2F(hi, 1), xb[i][t].y, fb);
                fb = fmaf(NIB2F(hi, 2), xb[i][t].z, fb); fb = fmaf(NIB2F(hi, 3), xb[i][t].w, fb);
            }
            // f = 0.5 + q/256 -> sum(q x) = 256 sum(f x) - 128 sum(x)
            const float qa = fmaf(256.f, fa, -128.f*sa[i]), qb = fmaf(256.f, fb, -128.f*sb[i]);
            acc += d*(fsc1*qa + fsc2*qb) - dm*(fm1*sa[i] + fm2*sb[i]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
        if (lane == 0) y[blockIdx.y*N + row] = acc;
    }
}


// V3: RPW rows unrolled, all their loads issued first (no double-buffer copies), lane-constant scale selectors
template <int NW, int RPW, int MINB>
__global__ void __launch_bounds__(NW*32, MINB) k_q4k3(const uint8_t * W, const float * x, float * y, const int * ids, size_t esz, int N) {
    constexpr int NBL = 2, nb = 8;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane >> 3, k = lane & 7, j = k >> 1, l0 = 16*(k & 1);
    const int row0 = (blockIdx.x*NW + warp)*RPW;
    const uint8_t * rp0 = W + (size_t) ids[blockIdx.y]*esz + (size_t) row0*nb*144 + g*144;
    uint4 h[RPW][NBL], q[RPW][NBL];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const uint4 * bp = (const uint4 *) (rp0 + (r*nb + 4*i)*144);
            h[r][i] = __ldg(bp); q[r][i] = __ldg(bp + 1 + k);
        }
    }
    float4 xa[NBL][4], xb[NBL][4]; float sa[NBL], sb[NBL];
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = g + 4*i;
        const float4 * pa = (const float4 *) (x + 256*b + 64*j + l0), * pb = (const float4 *) (x + 256*b + 64*j + 32 + l0);
        sa[i] = sb[i] = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) { xa[i][t] = __ldg(pa + t); xb[i][t] = __ldg(pb + t);
            sa[i] += (xa[i][t].x + xa[i][t].y) + (xa[i][t].z + xa[i][t].w); sb[i] += (xb[i][t].x + xb[i][t].y) + (xb[i][t].z + xb[i][t].w); }
    }
    // lane-constant selectors
    const bool hiS = j >= 2;
    const uint32_t sel = hiS ? ((2*j - 4) | ((2*j - 3) << 4)) : ((2*j) | ((2*j + 1) << 4));
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = 0.f;
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const uint4 hc = h[r][i], qc = q[r][i];
            uint32_t sc, mn;
            const uint32_t t03 = __byte_perm(hc.y, 0, sel), t47 = __byte_perm(hc.z, 0, sel), t811 = __byte_perm(hc.w, 0, sel);
            if (hiS) { sc = (t811 & 0x0F0F) | ((t03 >> 2) & 0x3030); mn = ((t811 >> 4) & 0x0F0F) | ((t47 >> 2) & 0x3030); }
            else     { sc = t03 & 0x3F3F; mn = t47 & 0x3F3F; }
            const float d = __half2float(__ushort_as_half((unsigned short) (hc.x & 0xFFFF)));
            const float dm = __half2float(__ushort_as_half((unsigned short) (hc.x >> 16)));
            const uint32_t w[4] = {qc.x, qc.y, qc.z, qc.w};
            float fa = 0.f, fb = 0.f;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t lo = w[t] & 0x0F0F0F0Fu, hi = (w[t] >> 4) & 0x0F0F0F0Fu;
                fa = fmaf(NIB2F(lo, 0), xa[i][t].x, fa); fa = fmaf(NIB2F(lo, 1), xa[i][t].y, fa);
                fa = fmaf(NIB2F(lo, 2), xa[i][t].z, fa); fa = fmaf(NIB2F(lo, 3), xa[i][t].w, fa);
                fb = fmaf(NIB2F(hi, 0), xb[i][t].x, fb); fb = fmaf(NIB2F(hi, 1), xb[i][t].y, fb);
                fb = fmaf(NIB2F(hi, 2), xb[i][t].z, fb); fb = fmaf(NIB2F(hi, 3), xb[i][t].w, fb);
            }
            const float fsc1 = __int_as_float(0x4B000000u | (sc & 0xFF)) - 8388608.0f, fsc2 = __int_as_float(0x4B000000u | (sc >> 8)) - 8388608.0f;
            const float fm1 = __int_as_float(0x4B000000u | (mn & 0xFF)) - 8388608.0f, fm2 = __int_as_float(0x4B000000u | (mn >> 8)) - 8388608.0f;
            const float qa = fmaf(256.f, fa, -128.f*sa[i]), qb = fmaf(256.f, fb, -128.f*sb[i]);
            acc[r] += d*(fsc1*qa + fsc2*qb) - dm*(fm1*sa[i] + fm2*sb[i]);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffff, acc[r], o);
    }
    if (lane < RPW && row0 + lane < N) {
        float v = acc[0];
#pragma unroll
        for (int r = 1; r < RPW; ++r) if (lane == r) v = acc[r];
        y[blockIdx.y*N + row0 + lane] = v;
    }
}

// V5: V3 + optional precomputed x half-sub-block sums (PS) and split accumulators (ACC2)
template <int NW, int RPW, int MINB, bool PS, bool ACC2>
__global__ void __launch_bounds__(NW*32, MINB) k_q4k5(const uint8_t * W, const float * x, const float2 * xs, float * y, const int * ids, size_t esz, int N) {
    constexpr int NBL = 2, nb = 8;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane >> 3, k = lane & 7, j = k >> 1, l0 = 16*(k & 1);
    const int row0 = (blockIdx.x*NW + warp)*RPW;
    const uint8_t * rp0 = W + (size_t) ids[blockIdx.y]*esz + (size_t) row0*nb*144 + g*144;
    uint4 h[RPW][NBL], q[RPW][NBL];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const uint4 * bp = (const uint4 *) (rp0 + (r*nb + 4*i)*144);
            h[r][i] = __ldg(bp); q[r][i] = __ldg(bp + 1 + k);
        }
    }
    float4 xa[NBL][4], xb[NBL][4]; float sa[NBL], sb[NBL];
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = g + 4*i;
        const float4 * pa = (const float4 *) (x + 256*b + 64*j + l0), * pb = (const float4 *) (x + 256*b + 64*j + 32 + l0);
#pragma unroll
        for (int t = 0; t < 4; ++t) { xa[i][t] = __ldg(pa + t); xb[i][t] = __ldg(pb + t); }
        if (PS) { const float2 s2 = __ldg(xs + 8*b + k); sa[i] = s2.x; sb[i] = s2.y; }
        else {
            sa[i] = sb[i] = 0.f;
#pragma unroll
            for (int t = 0; t < 4; ++t) { sa[i] += (xa[i][t].x + xa[i][t].y) + (xa[i][t].z + xa[i][t].w); sb[i] += (xb[i][t].x + xb[i][t].y) + (xb[i][t].z + xb[i][t].w); }
        }
    }
    const bool hiS = j >= 2;
    const uint32_t sel = hiS ? ((2*j - 4) | ((2*j - 3) << 4)) : ((2*j) | ((2*j + 1) << 4));
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = 0.f;
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const uint4 hc = h[r][i], qc = q[r][i];
            uint32_t sc, mn;
            const uint32_t t03 = __byte_perm(hc.y, 0, sel), t47 = __byte_perm(hc.z, 0, sel), t811 = __byte_perm(hc.w, 0, sel);
            if (hiS) { sc = (t811 & 0x0F0F) | ((t03 >> 2) & 0x3030); mn = ((t811 >> 4) & 0x0F0F) | ((t47 >> 2) & 0x3030); }
            else     { sc = t03 & 0x3F3F; mn = t47 & 0x3F3F; }
            const float d = __half2float(__ushort_as_half((unsigned short) (hc.x & 0xFFFF)));
            const float dm = __half2float(__ushort_as_half((unsigned short) (hc.x >> 16)));
            const uint32_t w[4] = {qc.x, qc.y, qc.z, qc.w};
            float fa = 0.f, fb = 0.f, fa2 = 0.f, fb2 = 0.f;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t lo = w[t] & 0x0F0F0F0Fu, hi = (w[t] >> 4) & 0x0F0F0F0Fu;
                float & A = (ACC2 && (t & 1)) ? fa2 : fa; float & B = (ACC2 && (t & 1)) ? fb2 : fb;
                A = fmaf(NIB2F(lo, 0), xa[i][t].x, A); A = fmaf(NIB2F(lo, 1), xa[i][t].y, A);
                A = fmaf(NIB2F(lo, 2), xa[i][t].z, A); A = fmaf(NIB2F(lo, 3), xa[i][t].w, A);
                B = fmaf(NIB2F(hi, 0), xb[i][t].x, B); B = fmaf(NIB2F(hi, 1), xb[i][t].y, B);
                B = fmaf(NIB2F(hi, 2), xb[i][t].z, B); B = fmaf(NIB2F(hi, 3), xb[i][t].w, B);
            }
            if (ACC2) { fa += fa2; fb += fb2; }
            const float fsc1 = __int_as_float(0x4B000000u | (sc & 0xFF)) - 8388608.0f, fsc2 = __int_as_float(0x4B000000u | (sc >> 8)) - 8388608.0f;
            const float fm1 = __int_as_float(0x4B000000u | (mn & 0xFF)) - 8388608.0f, fm2 = __int_as_float(0x4B000000u | (mn >> 8)) - 8388608.0f;
            const float qa = fmaf(256.f, fa, -128.f*sa[i]), qb = fmaf(256.f, fb, -128.f*sb[i]);
            acc[r] += d*(fsc1*qa + fsc2*qb) - dm*(fm1*sa[i] + fm2*sb[i]);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffff, acc[r], o);
    }
    if (lane < RPW && row0 + lane < N) {
        float v = acc[0];
#pragma unroll
        for (int r = 1; r < RPW; ++r) if (lane == r) v = acc[r];
        y[blockIdx.y*N + row0 + lane] = v;
    }
}

// V6: a warp keeps its x chunks (and their sums) in registers and walks RW consecutive rows, RPW at a time, loading the
// next RPW rows while it computes the current ones
template <int NW, int RPW, int MINB, int RW>
__global__ void __launch_bounds__(NW*32, MINB) k_q4k6(const uint8_t * W, const float * x, float * y, const int * ids, size_t esz, int N) {
    constexpr int NBL = 2, nb = 8, IT = RW/RPW;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane >> 3, k = lane & 7, j = k >> 1, l0 = 16*(k & 1);
    const int rb = (blockIdx.x*NW + warp)*RW;
    if (rb >= N) return;
    const uint8_t * ep = W + (size_t) ids[blockIdx.y]*esz + (size_t) rb*nb*144 + g*144;
    uint4 h[2][RPW][NBL], q[2][RPW][NBL];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int i = 0; i < NBL; ++i) { const uint4 * bp = (const uint4 *) (ep + (r*nb + 4*i)*144); h[0][r][i] = __ldg(bp); q[0][r][i] = __ldg(bp + 1 + k); }
    float4 xa[NBL][4], xb[NBL][4]; float sa[NBL], sb[NBL];
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = g + 4*i;
        const float4 * pa = (const float4 *) (x + 256*b + 64*j + l0), * pb = (const float4 *) (x + 256*b + 64*j + 32 + l0);
        sa[i] = sb[i] = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) { xa[i][t] = __ldg(pa + t); xb[i][t] = __ldg(pb + t);
            sa[i] += (xa[i][t].x + xa[i][t].y) + (xa[i][t].z + xa[i][t].w); sb[i] += (xb[i][t].x + xb[i][t].y) + (xb[i][t].z + xb[i][t].w); }
    }
    const bool hiS = j >= 2;
    const uint32_t sel = hiS ? ((2*j - 4) | ((2*j - 3) << 4)) : ((2*j) | ((2*j + 1) << 4));
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int cb = it & 1, nbuf = cb ^ 1;
        if (it + 1 < IT) {
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int i = 0; i < NBL; ++i) { const uint4 * bp = (const uint4 *) (ep + (((it + 1)*RPW + r)*nb + 4*i)*144); h[nbuf][r][i] = __ldg(bp); q[nbuf][r][i] = __ldg(bp + 1 + k); }
        }
        float acc[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            acc[r] = 0.f;
#pragma unroll
            for (int i = 0; i < NBL; ++i) {
                const uint4 hc = h[cb][r][i], qc = q[cb][r][i];
                uint32_t sc, mn;
                const uint32_t t03 = __byte_perm(hc.y, 0, sel), t47 = __byte_perm(hc.z, 0, sel), t811 = __byte_perm(hc.w, 0, sel);
                if (hiS) { sc = (t811 & 0x0F0F) | ((t03 >> 2) & 0x3030); mn = ((t811 >> 4) & 0x0F0F) | ((t47 >> 2) & 0x3030); }
                else     { sc = t03 & 0x3F3F; mn = t47 & 0x3F3F; }
                const float d = __half2float(__ushort_as_half((unsigned short) (hc.x & 0xFFFF)));
                const float dm = __half2float(__ushort_as_half((unsigned short) (hc.x >> 16)));
                const uint32_t w[4] = {qc.x, qc.y, qc.z, qc.w};
                float fa = 0.f, fb = 0.f;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint32_t lo = w[t] & 0x0F0F0F0Fu, hi = (w[t] >> 4) & 0x0F0F0F0Fu;
                    fa = fmaf(NIB2F(lo, 0), xa[i][t].x, fa); fa = fmaf(NIB2F(lo, 1), xa[i][t].y, fa);
                    fa = fmaf(NIB2F(lo, 2), xa[i][t].z, fa); fa = fmaf(NIB2F(lo, 3), xa[i][t].w, fa);
                    fb = fmaf(NIB2F(hi, 0), xb[i][t].x, fb); fb = fmaf(NIB2F(hi, 1), xb[i][t].y, fb);
                    fb = fmaf(NIB2F(hi, 2), xb[i][t].z, fb); fb = fmaf(NIB2F(hi, 3), xb[i][t].w, fb);
                }
                const float fsc1 = __int_as_float(0x4B000000u | (sc & 0xFF)) - 8388608.0f, fsc2 = __int_as_float(0x4B000000u | (sc >> 8)) - 8388608.0f;
                const float fm1 = __int_as_float(0x4B000000u | (mn & 0xFF)) - 8388608.0f, fm2 = __int_as_float(0x4B000000u | (mn >> 8)) - 8388608.0f;
                const float qa = fmaf(256.f, fa, -128.f*sa[i]), qb = fmaf(256.f, fb, -128.f*sb[i]);
                acc[r] += d*(fsc1*qa + fsc2*qb) - dm*(fm1*sa[i] + fm2*sb[i]);
            }
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffff, acc[r], o);
        if (lane < RPW) {
            float v = acc[0];
#pragma unroll
            for (int r = 1; r < RPW; ++r) if (lane == r) v = acc[r];
            y[blockIdx.y*N + rb + it*RPW + lane] = v;
        }
    }
}

// V4: V3 with x in shared memory (fewer registers), all their loads issued first (no double-buffer copies), lane-constant scale selectors
template <int NW, int RPW, int MINB>
__global__ void __launch_bounds__(NW*32, MINB) k_q4k4(const uint8_t * W, const float * x, float * y, const int * ids, size_t esz, int N) {
    constexpr int NBL = 2, nb = 8;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane >> 3, k = lane & 7, j = k >> 1, l0 = 16*(k & 1);
    const int row0 = (blockIdx.x*NW + warp)*RPW;
    const uint8_t * rp0 = W + (size_t) ids[blockIdx.y]*esz + (size_t) row0*nb*144 + g*144;
    uint4 h[RPW][NBL], q[RPW][NBL];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const uint4 * bp = (const uint4 *) (rp0 + (r*nb + 4*i)*144);
            h[r][i] = __ldg(bp); q[r][i] = __ldg(bp + 1 + k);
        }
    }
    __shared__ float4 xs[2048/4];
    for (int t = threadIdx.x; t < 2048/4; t += NW*32) xs[t] = __ldg((const float4 *) x + t);
    __syncthreads();
    float sa[NBL], sb[NBL];
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = g + 4*i;
        sa[i] = sb[i] = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) { const float4 a4 = xs[(256*b + 64*j + l0)/4 + t], b4 = xs[(256*b + 64*j + 32 + l0)/4 + t];
            sa[i] += (a4.x + a4.y) + (a4.z + a4.w); sb[i] += (b4.x + b4.y) + (b4.z + b4.w); }
    }
    // lane-constant selectors
    const bool hiS = j >= 2;
    const uint32_t sel = hiS ? ((2*j - 4) | ((2*j - 3) << 4)) : ((2*j) | ((2*j + 1) << 4));
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = 0.f;
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const uint4 hc = h[r][i], qc = q[r][i];
            uint32_t sc, mn;
            const uint32_t t03 = __byte_perm(hc.y, 0, sel), t47 = __byte_perm(hc.z, 0, sel), t811 = __byte_perm(hc.w, 0, sel);
            if (hiS) { sc = (t811 & 0x0F0F) | ((t03 >> 2) & 0x3030); mn = ((t811 >> 4) & 0x0F0F) | ((t47 >> 2) & 0x3030); }
            else     { sc = t03 & 0x3F3F; mn = t47 & 0x3F3F; }
            const float d = __half2float(__ushort_as_half((unsigned short) (hc.x & 0xFFFF)));
            const float dm = __half2float(__ushort_as_half((unsigned short) (hc.x >> 16)));
            const uint32_t w[4] = {qc.x, qc.y, qc.z, qc.w};
            float fa = 0.f, fb = 0.f;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t lo = w[t] & 0x0F0F0F0Fu, hi = (w[t] >> 4) & 0x0F0F0F0Fu;
                const int b = g + 4*i;
                const float4 xat = xs[(256*b + 64*j + l0)/4 + t], xbt = xs[(256*b + 64*j + 32 + l0)/4 + t];
                fa = fmaf(NIB2F(lo, 0), xat.x, fa); fa = fmaf(NIB2F(lo, 1), xat.y, fa);
                fa = fmaf(NIB2F(lo, 2), xat.z, fa); fa = fmaf(NIB2F(lo, 3), xat.w, fa);
                fb = fmaf(NIB2F(hi, 0), xbt.x, fb); fb = fmaf(NIB2F(hi, 1), xbt.y, fb);
                fb = fmaf(NIB2F(hi, 2), xbt.z, fb); fb = fmaf(NIB2F(hi, 3), xbt.w, fb);
            }
            const float fsc1 = __int_as_float(0x4B000000u | (sc & 0xFF)) - 8388608.0f, fsc2 = __int_as_float(0x4B000000u | (sc >> 8)) - 8388608.0f;
            const float fm1 = __int_as_float(0x4B000000u | (mn & 0xFF)) - 8388608.0f, fm2 = __int_as_float(0x4B000000u | (mn >> 8)) - 8388608.0f;
            const float qa = fmaf(256.f, fa, -128.f*sa[i]), qb = fmaf(256.f, fb, -128.f*sb[i]);
            acc[r] += d*(fsc1*qa + fsc2*qb) - dm*(fm1*sa[i] + fm2*sb[i]);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffff, acc[r], o);
    }
    if (lane < RPW && row0 + lane < N) {
        float v = acc[0];
#pragma unroll
        for (int r = 1; r < RPW; ++r) if (lane == r) v = acc[r];
        y[blockIdx.y*N + row0 + lane] = v;
    }
}

template <typename F> float tgraph(cudaStream_t s, F launch) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 200; ++i) launch();
    CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
    float best = 1e9;
    for (int r = 0; r < 5; ++r) { cudaEventRecord(a, s); cudaGraphLaunch(ge, s); cudaEventRecord(b, s); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); best = fminf(best, ms); }
    CK(cudaGetLastError());
    return 1000*best/200;
}
static void scmin(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; } else { d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4); m = (q[j+4] >> 4) | ((q[j] >> 6) << 4); }
}
int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0; CK(cudaSetDevice(dev));
    cudaStream_t s; cudaStreamCreate(&s);
    for (int K : {2048, 512}) {
        const int N = K == 2048 ? 512 : 2048, nb = K/256; const size_t rs = 144*nb, esz = rs*N, tot = esz*256;
        std::vector<uint8_t> hw(tot); srand(1);
        for (size_t i = 0; i < tot; ++i) hw[i] = rand();
        for (size_t blk = 0; blk < tot/144; ++blk) { __half d = __float2half(0.0005f*(1+rand()%50)), dm = __float2half(0.0002f*(1+rand()%50)); memcpy(&hw[blk*144], &d, 2); memcpy(&hw[blk*144+2], &dm, 2); }
        std::vector<float> hx(K); for (int i = 0; i < K; ++i) hx[i] = (rand()%2000 - 1000)/1000.f;
        int hid[8]; for (int i = 0; i < 8; ++i) hid[i] = (i*37 + 11) % 256;
        std::vector<double> ref(8*N);
        for (int e = 0; e < 8; ++e) for (int r = 0; r < N; ++r) { double acc = 0; const uint8_t * rp = &hw[(size_t)hid[e]*esz + (size_t)r*rs];
            for (int b = 0; b < nb; ++b) { const uint8_t * bp = rp + 144*b; __half hd, hm; memcpy(&hd, bp, 2); memcpy(&hm, bp+2, 2); double d = __half2float(hd), dm = __half2float(hm);
                for (int jj = 0; jj < 4; ++jj) { int sc1, m1, sc2, m2; scmin(2*jj, bp+4, sc1, m1); scmin(2*jj+1, bp+4, sc2, m2);
                    for (int l = 0; l < 32; ++l) { const uint8_t qq = bp[16 + 32*jj + l]; acc += (d*sc1*(qq & 0xF) - dm*m1)*hx[256*b + 64*jj + l] + (d*sc2*(qq >> 4) - dm*m2)*hx[256*b + 64*jj + 32 + l]; } } }
            ref[e*N + r] = acc; }
        uint8_t * dw; float * dx, * dy; int * did;
        CK(cudaMalloc(&dw, tot)); CK(cudaMalloc(&dx, 4*K)); CK(cudaMalloc(&dy, 4*8*N)); CK(cudaMalloc(&did, 32));
        CK(cudaMemcpy(dw, hw.data(), tot, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, hx.data(), 4*K, cudaMemcpyHostToDevice)); CK(cudaMemcpy(did, hid, 32, cudaMemcpyHostToDevice)); int * did0; CK(cudaMalloc(&did0, 32)); CK(cudaMemset(did0, 0, 32)); std::vector<float> hxs(K/16); for (int c = 0; c < K/16; ++c) { double t = 0; for (int e = 0; e < 16; ++e) t += hx[16*c + e]; hxs[c] = (float) t; }
        // xs[8*b + k] = (sum of x over the lane chunk of sub-block 2j, same for 2j+1), j = k>>1, l0 = 16*(k&1)
        std::vector<float> hxs2(2*(K/256)*8); for (int b = 0; b < K/256; ++b) for (int kk = 0; kk < 8; ++kk) { int jj = kk >> 1, l = 16*(kk & 1);
            hxs2[2*(8*b+kk)] = hxs[(256*b + 64*jj + l)/16]; hxs2[2*(8*b+kk)+1] = hxs[(256*b + 64*jj + 32 + l)/16]; }
        float2 * dxs; CK(cudaMalloc(&dxs, 4*hxs2.size())); CK(cudaMemcpy(dxs, hxs2.data(), 4*hxs2.size(), cudaMemcpyHostToDevice));
        auto check = [&]() { std::vector<float> hy(8*N); cudaMemcpy(hy.data(), dy, 4*8*N, cudaMemcpyDeviceToHost); double e = 0, m = 0; for (int i = 0; i < 8*N; ++i) { e = fmax(e, fabs(hy[i]-ref[i])); m = fmax(m, fabs(ref[i])); } return e/m; };
        float tr = 1e9; for (int gx : {8, 16, 32, 64}) tr = fminf(tr, tgraph(s, [&]{ k_read<<<dim3(gx, 8), 256, 0, s>>>(dw, did, esz, dy); }));
        printf("dev %d q4_K [%d x %d] x 8 experts %.2f MB: read %.1f us (%.0f GB/s)\n", dev, K, N, 8*esz/1e6, tr, 8*esz/tr/1e3);
        if (K == 2048) {
#define T(NW, RPW, MB) { float t = tgraph(s, [&]{ k_q4k<2, NW, RPW, MB><<<dim3((N + NW*RPW - 1)/(NW*RPW), 8), NW*32, 0, s>>>(dw, dx, dy, did, esz, N); }); printf("   xreg NW%d RPW%-2d MINB%-2d %6.1f us (%3.0f GB/s) err %.1e\n", NW, RPW, MB, t, 8*esz/t/1e3, check()); }
            T(2, 4, 8) T(4, 4, 4)
#define T2(NW, RPW, MB) { float t = tgraph(s, [&]{ k_q4k<2, NW, RPW, MB, false, true><<<dim3((N + NW*RPW - 1)/(NW*RPW), 8), NW*32, 0, s>>>(dw, dx, dy, did, esz, N); }); printf("   V2 NW%d RPW%-2d MINB%-2d %6.1f us (%3.0f GB/s) err %.1e\n", NW, RPW, MB, t, 8*esz/t/1e3, check()); }
            T2(2, 4, 8) T2(4, 4, 4) T2(4, 2, 8) T2(1, 4, 16) T2(2, 2, 16)
#define T3(NW, RPW, MB) { float t = tgraph(s, [&]{ k_q4k3<NW, RPW, MB><<<dim3((N + NW*RPW - 1)/(NW*RPW), 8), NW*32, 0, s>>>(dw, dx, dy, did, esz, N); }); printf("   V3 NW%d RPW%-2d MINB%-2d %6.1f us (%3.0f GB/s) err %.1e\n", NW, RPW, MB, t, 8*esz/t/1e3, check()); }
#define T3L(NW, RPW, MB) { float t = tgraph(s, [&]{ k_q4k3<NW, RPW, MB><<<dim3((N + NW*RPW - 1)/(NW*RPW), 8), NW*32, 0, s>>>(dw, dx, dy, did0, esz, N); }); printf("   V3 L2-resident (8x same expert) NW%d RPW%-2d MINB%-2d %6.1f us\n", NW, RPW, MB, t); }
#define T5(NW, RPW, MB, PS, A2, IDS) { float t = tgraph(s, [&]{ k_q4k5<NW, RPW, MB, PS, A2><<<dim3((N + NW*RPW - 1)/(NW*RPW), 8), NW*32, 0, s>>>(dw, dx, dxs, dy, IDS, esz, N); }); printf("   V5 %s PS%d ACC2%d NW%d RPW%-2d MINB%-2d %6.1f us err %.1e\n", IDS == did0 ? "L2 " : "DRAM", PS, A2, NW, RPW, MB, t, check()); }
#define T6(NW, RPW, MB, RW, IDS) { float t = tgraph(s, [&]{ k_q4k6<NW, RPW, MB, RW><<<dim3((N + NW*RW - 1)/(NW*RW), 8), NW*32, 0, s>>>(dw, dx, dy, IDS, esz, N); }); printf("   V6 %s NW%d RPW%d MINB%-2d RW%-2d %6.1f us (%3.0f GB/s) err %.1e\n", IDS == did0 ? "L2 " : "DRAM", NW, RPW, MB, RW, t, 8*esz/t/1e3, check()); }
            T6(4, 1, 8, 8, did0) T6(4, 1, 8, 4, did0) T6(4, 2, 4, 8, did0) T6(2, 1, 8, 8, did0) T6(4, 1, 6, 16, did0)
            T6(4, 1, 8, 8, did) T6(4, 1, 8, 4, did) T6(4, 2, 4, 8, did) T6(2, 1, 8, 8, did) T6(4, 1, 6, 16, did) T6(2, 1, 16, 4, did) T6(8, 1, 4, 4, did)
            T5(4, 2, 8, false, false, did0) T5(4, 2, 8, true, false, did0) T5(4, 2, 8, false, true, did0) T5(4, 2, 8, true, true, did0)
            T5(2, 4, 8, true, true, did0) T5(4, 2, 8, true, true, did) T5(2, 4, 8, true, true, did)
            T3L(4, 2, 8) T3L(2, 4, 8) T3L(4, 1, 8)
#define TNL(NW, RPW, MB) { float t = tgraph(s, [&]{ k_q4k<2, NW, RPW, MB, true><<<dim3((N + NW*RPW - 1)/(NW*RPW), 8), NW*32, 0, s>>>(dw, dx, dy, did0, esz, N); }); printf("   NOCOMP L2-resident NW%d RPW%-2d MINB%-2d %6.1f us\n", NW, RPW, MB, t); }
            TNL(2, 4, 8) TNL(4, 2, 8)
            T3(4, 1, 8) T3(4, 2, 8) T3(2, 2, 16) T3(4, 2, 6) T3(8, 1, 6) T3(4, 4, 4) T3(2, 4, 8)
#define T4(NW, RPW, MB) { float t = tgraph(s, [&]{ k_q4k4<NW, RPW, MB><<<dim3((N + NW*RPW - 1)/(NW*RPW), 8), NW*32, 0, s>>>(dw, dx, dy, did, esz, N); }); printf("   V4 NW%d RPW%-2d MINB%-2d %6.1f us (%3.0f GB/s) err %.1e\n", NW, RPW, MB, t, 8*esz/t/1e3, check()); }
            T4(4, 2, 8) T4(4, 4, 4) T4(8, 2, 4) T4(4, 4, 8) T4(8, 4, 4) T4(8, 1, 8) T4(4, 2, 12)
#define TN(NW, RPW, MB) { float t = tgraph(s, [&]{ k_q4k<2, NW, RPW, MB, true><<<dim3((N + NW*RPW - 1)/(NW*RPW), 8), NW*32, 0, s>>>(dw, dx, dy, did, esz, N); }); printf("   NOCOMP NW%d RPW%-2d MINB%-2d %6.1f us (%3.0f GB/s)\n", NW, RPW, MB, t, 8*esz/t/1e3); }
            TN(1, 4, 16) TN(2, 4, 8) TN(4, 4, 4) TN(4, 2, 8) TN(8, 1, 8) TN(4, 1, 16)
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(did);
    }
    return 0;
}
