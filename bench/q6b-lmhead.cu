// lm_head q6_K GEMV experiments: K=2048, N=248320 (Qwen4). Variants of the kernel in kepler-gemv.cu.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define QK_K 256
struct block_q6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)
static float h2f(uint16_t h) { __half x; memcpy(&x, &h, 2); return __half2float(x); }
static uint16_t f2h(float f) { __half x = __float2half(f); uint16_t h; memcpy(&h, &x, 2); return h; }
#define KG_B2F(t, k) __int_as_float(__byte_perm((t), 0x3F000000u, 0x7044u | ((k) << 8)))
#define KG_B2F16(t,k) __int_as_float(__byte_perm((t), 0x3F000000u, 0x7404u | ((k) << 4)))
static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, 32);
    return x;
}
// MODE: 0 = current, 1 = fake-aligned (wrong numbers), 2 = loads only, 3 = scales via PRMT
static __device__ __forceinline__ uint32_t ldcg(const uint32_t * p) { uint32_t v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
static __device__ __forceinline__ uint32_t ldca(const uint32_t * p) { uint32_t v; asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
template <int MODE> static __device__ __forceinline__ uint32_t ld1(const uint32_t * p) {
    if (MODE == 4 || MODE == 6) return ldcg(p);
    if (MODE == 5) return ldca(p);
    return __ldg(p);
}
template <bool M2, int MODE>
static __device__ __forceinline__ uint32_t ldw(const char * p) {
    if (MODE >= 4) {
        if (!M2) return ld1<MODE>((const uint32_t *) p);
        const uint32_t * a = (const uint32_t *) (p - 2);
        return __byte_perm(ld1<MODE>(a), ld1<MODE>(a + 1), 0x5432);
    }
    if (!M2 || MODE == 1) {
        return __ldg((const uint32_t *) ((uintptr_t) p & ~(uintptr_t) 3));
    }
    const uint32_t * a = (const uint32_t *) (p - 2);
    return __byte_perm(__ldg(a), __ldg(a + 1), 0x5432);
}
template <int R, bool M2, int MODE>
static __device__ __forceinline__ void step(const char * __restrict__ W, const float * __restrict__ x, float * acc,
        const int row0, const int nrows, const int64_t row_stride, const int ib, const int n, const int l) {
    const float4 * xp = (const float4 *) (x + ib*QK_K + 128*n + l);
    const float4 x0 = __ldg(xp), x1 = __ldg(xp + 8), x2 = __ldg(xp + 16), x3 = __ldg(xp + 24);
    const float s0 = (x0.x + x0.y) + (x0.z + x0.w), s1 = (x1.x + x1.y) + (x1.z + x1.w);
    const float s2 = (x2.x + x2.y) + (x2.z + x2.w), s3 = (x3.x + x3.y) + (x3.z + x3.w);
    const int is = l >> 4;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, nrows - 1);
        const char * b = W + row*row_stride + (int64_t) ib*210;
        const uint32_t qlo = ldw<M2,MODE>(b + 64*n + l);
        const uint32_t qhi = ldw<M2,MODE>(b + 64*n + 32 + l);
        const uint32_t qh  = ldw<M2,MODE>(b + 128 + 32*n + l);
        const float d = __half2float(__ushort_as_half(__ldg((const unsigned short *) (b + 208))));
        const uint32_t sa = ldw<M2,MODE>(b + 192 + 8*n), sb = ldw<M2,MODE>(b + 192 + 8*n + 4);
        if (MODE == 2 || MODE == 6) {
            acc[r] += __int_as_float((qlo ^ qhi ^ qh ^ sa ^ sb) & 0x3fffffff) * d + x0.x + x1.x + x2.x + x3.x;
            continue;
        }
        const uint32_t v1 = (qlo & 0x0F0F0F0Fu)        | ((qh << 4) & 0x30303030u);
        const uint32_t v2 = (qhi & 0x0F0F0F0Fu)        | ((qh << 2) & 0x30303030u);
        const uint32_t v3 = ((qlo >> 4) & 0x0F0F0F0Fu) | ( qh       & 0x30303030u);
        const uint32_t v4 = ((qhi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
        float a1 = KG_B2F(v1,0)*x0.x; a1 = fmaf(KG_B2F(v1,1), x0.y, a1); a1 = fmaf(KG_B2F(v1,2), x0.z, a1); a1 = fmaf(KG_B2F(v1,3), x0.w, a1);
        float a2 = KG_B2F(v2,0)*x1.x; a2 = fmaf(KG_B2F(v2,1), x1.y, a2); a2 = fmaf(KG_B2F(v2,2), x1.z, a2); a2 = fmaf(KG_B2F(v2,3), x1.w, a2);
        float a3 = KG_B2F(v3,0)*x2.x; a3 = fmaf(KG_B2F(v3,1), x2.y, a3); a3 = fmaf(KG_B2F(v3,2), x2.z, a3); a3 = fmaf(KG_B2F(v3,3), x2.w, a3);
        float a4 = KG_B2F(v4,0)*x3.x; a4 = fmaf(KG_B2F(v4,1), x3.y, a4); a4 = fmaf(KG_B2F(v4,2), x3.z, a4); a4 = fmaf(KG_B2F(v4,3), x3.w, a4);
        float c1, c2, c3, c4;
        if (MODE == 3) {
            const uint32_t ua = sa ^ 0x80808080u, ub = sb ^ 0x80808080u;
            // 65536*(0.5 + u/65536) - 32896 = u - 128 = signed scale
            c1 = fmaf(65536.f, KG_B2F16(ua, is),   -32896.f); c2 = fmaf(65536.f, KG_B2F16(ua, is+2), -32896.f);
            c3 = fmaf(65536.f, KG_B2F16(ub, is),   -32896.f); c4 = fmaf(65536.f, KG_B2F16(ub, is+2), -32896.f);
        } else {
            c1 = (float) (int8_t) (sa >> (8*is)); c2 = (float) (int8_t) (sa >> (8*(is+2)));
            c3 = (float) (int8_t) (sb >> (8*is)); c4 = (float) (int8_t) (sb >> (8*(is+2)));
        }
        acc[r] = fmaf(d, c1*fmaf(256.f, a1, -160.f*s0) + c2*fmaf(256.f, a2, -160.f*s1)
                       + c3*fmaf(256.f, a3, -160.f*s2) + c4*fmaf(256.f, a4, -160.f*s3), acc[r]);
    }
}
template <int R, int NW, int MINB, int MODE>
__global__ void __launch_bounds__(NW*32, MINB) kq6(const char * W, const float * x, float * y, int nrows, int nb, int64_t row_stride) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x*NW + threadIdx.x/32) * R;
    if (row0 >= nrows) return;
    const int half16 = lane >> 4, n = (lane >> 3) & 1, l = 4*(lane & 7);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int base = 0; base < nb; base += 4) {
        const int ib = base + 2*half16;
        if (ib < nb) {
            step<R, false, MODE>(W, x, acc, row0, nrows, row_stride, ib,     n, l);
            step<R, true , MODE>(W, x, acc, row0, nrows, row_stride, ib + 1, n, l);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) y[row0 + r] = v;
    }
}

// smem-staged: a warp copies one 8-block row chunk (1680 B, 16-aligned) with wide loads, then decodes from smem.
template <bool M2>
static __device__ __forceinline__ uint32_t lds(const char * p) {
    if (!M2) return *(const uint32_t *) p;
    const uint32_t * a = (const uint32_t *) (p - 2);
    return __byte_perm(a[0], a[1], 0x5432);
}
template <bool M2, bool SCP>
static __device__ __forceinline__ float sdec(const char * b, const float4 * xv, const float * sx, const int n, const int l) {
    const int is = l >> 4;
    const uint32_t qlo = lds<M2>(b + 64*n + l);
    const uint32_t qhi = lds<M2>(b + 64*n + 32 + l);
    const uint32_t qh  = lds<M2>(b + 128 + 32*n + l);
    const float d = __half2float(__ushort_as_half(*(const unsigned short *) (b + 208)));
    const uint32_t sa = lds<M2>(b + 192 + 8*n), sb = lds<M2>(b + 192 + 8*n + 4);
    const uint32_t v1 = (qlo & 0x0F0F0F0Fu)        | ((qh << 4) & 0x30303030u);
    const uint32_t v2 = (qhi & 0x0F0F0F0Fu)        | ((qh << 2) & 0x30303030u);
    const uint32_t v3 = ((qlo >> 4) & 0x0F0F0F0Fu) | ( qh       & 0x30303030u);
    const uint32_t v4 = ((qhi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
    float a1 = KG_B2F(v1,0)*xv[0].x; a1 = fmaf(KG_B2F(v1,1), xv[0].y, a1); a1 = fmaf(KG_B2F(v1,2), xv[0].z, a1); a1 = fmaf(KG_B2F(v1,3), xv[0].w, a1);
    float a2 = KG_B2F(v2,0)*xv[1].x; a2 = fmaf(KG_B2F(v2,1), xv[1].y, a2); a2 = fmaf(KG_B2F(v2,2), xv[1].z, a2); a2 = fmaf(KG_B2F(v2,3), xv[1].w, a2);
    float a3 = KG_B2F(v3,0)*xv[2].x; a3 = fmaf(KG_B2F(v3,1), xv[2].y, a3); a3 = fmaf(KG_B2F(v3,2), xv[2].z, a3); a3 = fmaf(KG_B2F(v3,3), xv[2].w, a3);
    float a4 = KG_B2F(v4,0)*xv[3].x; a4 = fmaf(KG_B2F(v4,1), xv[3].y, a4); a4 = fmaf(KG_B2F(v4,2), xv[3].z, a4); a4 = fmaf(KG_B2F(v4,3), xv[3].w, a4);
    float c1, c2, c3, c4;
    if (SCP) {
        const uint32_t ua = sa ^ 0x80808080u, ub = sb ^ 0x80808080u;
        c1 = fmaf(65536.f, KG_B2F16(ua, is),   -32896.f); c2 = fmaf(65536.f, KG_B2F16(ua, is+2), -32896.f);
        c3 = fmaf(65536.f, KG_B2F16(ub, is),   -32896.f); c4 = fmaf(65536.f, KG_B2F16(ub, is+2), -32896.f);
    } else {
        c1 = (float) (int8_t) (sa >> (8*is)); c2 = (float) (int8_t) (sa >> (8*(is+2)));
        c3 = (float) (int8_t) (sb >> (8*is)); c4 = (float) (int8_t) (sb >> (8*(is+2)));
    }
    return d*(c1*fmaf(256.f, a1, sx[0]) + c2*fmaf(256.f, a2, sx[1]) + c3*fmaf(256.f, a3, sx[2]) + c4*fmaf(256.f, a4, sx[3]));
}
template <bool M2>
static __device__ __forceinline__ float sdec2(const char * b, const float4 c, const float4 * xv, const float * sx, const int n, const int l) {
    const uint32_t qlo = lds<M2>(b + 64*n + l);
    const uint32_t qhi = lds<M2>(b + 64*n + 32 + l);
    const uint32_t qh  = lds<M2>(b + 128 + 32*n + l);
    const uint32_t v1 = (qlo & 0x0F0F0F0Fu)        | ((qh << 4) & 0x30303030u);
    const uint32_t v2 = (qhi & 0x0F0F0F0Fu)        | ((qh << 2) & 0x30303030u);
    const uint32_t v3 = ((qlo >> 4) & 0x0F0F0F0Fu) | ( qh       & 0x30303030u);
    const uint32_t v4 = ((qhi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
    float a1 = KG_B2F(v1,0)*xv[0].x; a1 = fmaf(KG_B2F(v1,1), xv[0].y, a1); a1 = fmaf(KG_B2F(v1,2), xv[0].z, a1); a1 = fmaf(KG_B2F(v1,3), xv[0].w, a1);
    float a2 = KG_B2F(v2,0)*xv[1].x; a2 = fmaf(KG_B2F(v2,1), xv[1].y, a2); a2 = fmaf(KG_B2F(v2,2), xv[1].z, a2); a2 = fmaf(KG_B2F(v2,3), xv[1].w, a2);
    float a3 = KG_B2F(v3,0)*xv[2].x; a3 = fmaf(KG_B2F(v3,1), xv[2].y, a3); a3 = fmaf(KG_B2F(v3,2), xv[2].z, a3); a3 = fmaf(KG_B2F(v3,3), xv[2].w, a3);
    float a4 = KG_B2F(v4,0)*xv[3].x; a4 = fmaf(KG_B2F(v4,1), xv[3].y, a4); a4 = fmaf(KG_B2F(v4,2), xv[3].z, a4); a4 = fmaf(KG_B2F(v4,3), xv[3].w, a4);
    return c.x*fmaf(256.f, a1, sx[0]) + c.y*fmaf(256.f, a2, sx[1]) + c.z*fmaf(256.f, a3, sx[2]) + c.w*fmaf(256.f, a4, sx[3]);
}
// RPW rows per warp, one after another; x of the chunk stays in registers. PF: prefetch the next row into registers.
template <int NW, int MINB, int RPW, bool PF, bool SCP, int OM = 0, bool SP = false, int PD = 1>
__global__ void __launch_bounds__(NW*32, MINB) kq6s(const char * W, const float * x, float * y, int nrows, int nb, int64_t row_stride) {
    __shared__ uint4 sm_all[NW][105];
    __shared__ float4 sc_all[NW][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    float4 * scs = sc_all[warp];
    uint4 * sm = sm_all[warp];
    const char * smc = (const char *) sm;
    const int row0 = (blockIdx.x*NW + warp) * RPW;
    if (row0 >= nrows) return;
    const int half16 = lane >> 4, n = (lane >> 3) & 1, l = 4*(lane & 7);
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) acc[r] = 0.0f;
    for (int c = 0; c < nb; c += 8) {
        float4 xv[4][4]; float sx[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {   // blocks 2*half16 + {0,1,4,5}
            const int jb = 2*half16 + (k & 1) + 4*(k >> 1);
            const float4 * xp = (const float4 *) (x + (c + jb)*QK_K + 128*n + l);
#pragma unroll
            for (int i = 0; i < 4; ++i) { xv[k][i] = __ldg(xp + 8*i); sx[k][i] = -160.f*((xv[k][i].x + xv[k][i].y) + (xv[k][i].z + xv[k][i].w)); }
        }
        uint4 pf[PD][4];
        auto ld = [&](int r, uint4 * dst) {
            const uint4 * src = (const uint4 *) (W + (int64_t) min(row0 + r, nrows - 1)*row_stride + (int64_t) c*210);
#pragma unroll
            for (int i = 0; i < 4; ++i) if (lane + 32*i < 105) dst[i] = __ldg(src + lane + 32*i);
        };
#pragma unroll
        for (int p = 0; p < PD; ++p) if (OM != 2 && p < RPW) ld(p, pf[p]);
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            uint4 * cur = pf[r % PD];
#pragma unroll
            for (int i = 0; i < 4; ++i) if (lane + 32*i < 105) sm[lane + 32*i] = cur[i];
            if (SP) {   // lane t: block t/4, n = (t/2)&1, is = t&1 -> d*sc[8n + is + {0,2,4,6}]
                __syncwarp();
                const signed char * sb = (const signed char *) smc + (lane >> 2)*210 + 192 + 8*((lane >> 1) & 1) + (lane & 1);
                const float d = __half2float(__ushort_as_half(*(const unsigned short *) (smc + (lane >> 2)*210 + 208)));
                scs[lane] = make_float4(d*sb[0], d*sb[2], d*sb[4], d*sb[6]);
            }
            __syncwarp();
            if (OM != 2 && r + PD < RPW) ld(r + PD, cur);
            float t = 0.0f;
            if (OM == 1) { const uint32_t * w = (const uint32_t *) smc; t = __int_as_float(w[lane] & 0x3fffffff); }
#pragma unroll
            for (int k = 0; k < (OM == 1 ? 0 : 4); ++k) {
                const int jb = 2*half16 + (k & 1) + 4*(k >> 1);
                if (SP) {
                    const float4 c = scs[jb*4 + 2*n + (l >> 4)];
                    if (k & 1) t += sdec2<true >(smc + jb*210, c, xv[k], sx[k], n, l);
                    else       t += sdec2<false>(smc + jb*210, c, xv[k], sx[k], n, l);
                    continue;
                }
                if (k & 1) t += sdec<true,  SCP>(smc + jb*210, xv[k], sx[k], n, l);
                else       t += sdec<false, SCP>(smc + jb*210, xv[k], sx[k], n, l);
            }
            acc[r] += t;
            __syncwarp();
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) y[row0 + r] = v;
    }
}
static void ref_gemv(const block_q6_K * W, const float * x, double * y, int N, int K) {
    const int nb = K / QK_K;
    for (int r = 0; r < N; ++r) {
        double acc = 0;
        for (int ib = 0; ib < nb; ++ib) {
            const block_q6_K & b = W[(size_t) r*nb + ib];
            const double d = h2f(b.d);
            const float * xb = x + ib*QK_K;
            for (int n = 0; n < 2; ++n) {
                const uint8_t * ql = b.ql + 64*n; const uint8_t * qh = b.qh + 32*n; const int8_t * sc = b.scales + 8*n;
                for (int l = 0; l < 32; ++l) {
                    const int is = l/16;
                    const int q1 = (int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                    acc += d*sc[is+0]*q1*xb[128*n + l +  0] + d*sc[is+2]*q2*xb[128*n + l + 32]
                         + d*sc[is+4]*q3*xb[128*n + l + 64] + d*sc[is+6]*q4*xb[128*n + l + 96];
                }
            }
        }
        y[r] = acc;
    }
}
char * dW; float * dx, * dy; int N, K, nb; size_t bytes; std::vector<double> yr; int nref;
template <typename F>
static void runf(const char * name, F launch) {
    launch();
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    const int iters = bytes > 1e8 ? 20 : 200;
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) launch();
    cudaEventRecord(b); CK(cudaEventSynchronize(b));
    float ms; cudaEventElapsedTime(&ms, a, b); const float us = ms*1000.f/iters;
    std::vector<float> hy(nref); CK(cudaMemcpy(hy.data(), dy, nref*4, cudaMemcpyDeviceToHost));
    double err = 0, mag = 0; for (int i = 0; i < nref; ++i) { err = fmax(err, fabs(hy[i]-yr[i])); mag = fmax(mag, fabs(yr[i])); }
    printf("%-22s %8.1f us %6.1f GB/s  rel %.2e\n", name, us, bytes/us/1e3, err/mag);
}
template <int R, int NW, int MINB, int MODE>
static void run(const char * name) {
    const int grid = ((N + R - 1)/R + NW - 1) / NW;
    runf(name, [=]{ kq6<R, NW, MINB, MODE><<<grid, NW*32>>>(dW, dx, dy, N, nb, (int64_t) nb*210); });
}
template <int NW, int MINB, int RPW, bool PF, bool SCP, int OM = 0, bool SP = false, int PD = 1>
static void runs(const char * name) {
    const int grid = ((N + RPW - 1)/RPW + NW - 1) / NW;
    runf(name, [=]{ kq6s<NW, MINB, RPW, PF, SCP, OM, SP, PD><<<grid, NW*32>>>(dW, dx, dy, N, nb, (int64_t) nb*210); });
}
int main(int argc, char ** argv) {
    CK(cudaDeviceSetSharedMemConfig(cudaSharedMemBankSizeEightByte));
    const int shapes[][2] = { {2048, 248320}, {4096, 248320}, {12288, 4096}, {4096, 4096}, {4096, 1024}, {2048, 512}, {4096, 12288} };
    for (auto & sh : shapes) {
    K = sh[0]; N = sh[1]; nb = K / QK_K;
    srand(2);
    std::vector<block_q6_K> hW((size_t) N*nb);
    for (auto & b : hW) {
        for (auto & c : b.ql) c = rand() & 0xFF;
        for (auto & c : b.qh) c = rand() & 0xFF;
        for (auto & c : b.scales) c = (int8_t) ((rand() % 255) - 127);
        b.d = f2h(0.0005f + 0.001f*(rand()/(float)RAND_MAX));
    }
    std::vector<float> hx(K); for (auto & v : hx) v = 2.f*(rand()/(float)RAND_MAX) - 1.f;
    bytes = hW.size()*sizeof(block_q6_K);
    CK(cudaMalloc(&dW, bytes)); CK(cudaMalloc(&dx, K*4)); CK(cudaMalloc(&dy, N*4));
    CK(cudaMemcpy(dW, hW.data(), bytes, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, hx.data(), K*4, cudaMemcpyHostToDevice));
    nref = N < 1024 ? N : 1024; yr.resize(nref); ref_gemv(hW.data(), hx.data(), yr.data(), nref, K);
    printf("K=%d N=%d\n", K, N);
    run<4,4,4,0>("  cur R4NW4m4");
    runs<8,2,8,true,false>("  st R8");
    runs<8,2,4,true,false>("  st R4");
    runs<8,2,2,true,false>("  st R2");
    runs<8,2,1,true,false>("  st R1");
    runs<4,4,1,true,false>("  st NW4 R1");
    cudaFree(dW); cudaFree(dx); cudaFree(dy);
    }
}
