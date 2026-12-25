#pragma once
#include <cstdint>
#include <cuda_fp16.h>
static constexpr int KQ_D  = 256; // dims per head
static constexpr int KQ_NH = 8;   // Q heads per K/V head
static constexpr int KQ_HW = 4;   // heads per warp
static constexpr int KQ_NB = 32;  // cells per softmax batch
static constexpr int KQ_KB = 4;   // cells loaded at once

// the 8 consecutive dims of a q8_0 row that this lane owns: 34-byte blocks, the bytes start at 34*b + 2 (4-byte aligned for odd b)
static __device__ __forceinline__ void kq_load(const char * row, int lane, uint32_t & w0, uint32_t & w1, uint32_t & w2, float & d) {
    const int b   = lane >> 2;
    const int off = 34*b + 2 + 8*(lane & 3);
    const uint32_t * p = (const uint32_t *) row + (off >> 2);
    w0 = __ldg(p);
    w1 = __ldg(p + 1);
    w2 = __ldg(p + ((off & 2) ? 2 : 1));
    d  = __half2float(__ldg((const __half *) row + 17*b));
}

static __device__ __forceinline__ void kq_decode(float * x, uint32_t w0, uint32_t w1, uint32_t w2, float d, int sel) {
    const uint32_t lo = __byte_perm(w0, w1, sel) ^ 0x80808080u;
    const uint32_t hi = __byte_perm(w1, w2, sel) ^ 0x80808080u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i]     = (__uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7440 + i)) - 8388736.0f)*d;
        x[i + 4] = (__uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7440 + i)) - 8388736.0f)*d;
    }
}

// s[j] summed over groups of 2*H lanes ends up in s[0] of lane j of each group
template <int H> static __device__ __forceinline__ void kq_scatter(float * s, int lane) {
    if constexpr (H > 0) {
        const bool up = lane & H;
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const float x = s[i];
            const float y = s[i + H];
            s[i] = (up ? y : x) + __shfl_xor(up ? x : y, H);
        }
        kq_scatter<H/2>(s, lane);
    }
}

static __global__ void __launch_bounds__(32*KQ_NH/KQ_HW, 8) kepler_qsa_pp_q8_0(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const int * __restrict__ rows, float * __restrict__ dst, const float scale, const int cap, const int n_kv_head,
        const int64_t nb02, const int64_t nb03, const int64_t nb11, const int64_t nb12, const int64_t nb21, const int64_t nb22) {
    constexpr int NT = 32*KQ_NH/KQ_HW;
    constexpr int NS = KQ_KB*KQ_HW;

    __shared__ float A[KQ_NH][KQ_D];             // scaled Q
    __shared__ float P[KQ_NH/4][KQ_NB][4];       // scores, then probabilities

    const int lane  = threadIdx.x & 31;
    const int hg    = threadIdx.x >> 5;
    const int token = blockIdx.x / n_kv_head;
    const int kvh   = blockIdx.x - token*n_kv_head;

    Q    += token*nb03 + kvh*KQ_NH*nb02;
    K    += kvh*nb12;
    V    += kvh*nb22;
    rows += (int64_t) token*(cap + 1);
    dst  += (int64_t) blockIdx.x*KQ_NH*KQ_D;

    for (int i = threadIdx.x; i < KQ_NH*KQ_D/4; i += NT) {
        float4 q = __ldg((const float4 *) (Q + (i/(KQ_D/4))*nb02) + i % (KQ_D/4));
        q.x *= scale; q.y *= scale; q.z *= scale; q.w *= scale;
        ((float4 *) A)[i] = q;
    }
    __syncthreads();

    const int n   = rows[cap];
    const int sel = ((lane >> 2) & 1) ? 0x3210 : 0x5432;

    float acc[KQ_HW][8];
    float mx[KQ_HW];
    float sm[KQ_HW];
#pragma unroll
    for (int h = 0; h < KQ_HW; ++h) {
        mx[h] = -1e30f;
        sm[h] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[h][i] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < n; k0 += KQ_NB) {
        {
            float q[KQ_HW][8];
#pragma unroll
            for (int h = 0; h < KQ_HW; ++h) {
                const float4 * qp = (const float4 *) &A[hg*KQ_HW + h][lane*8];
                const float4 a = qp[0];
                const float4 b = qp[1];
                q[h][0] = a.x; q[h][1] = a.y; q[h][2] = a.z; q[h][3] = a.w;
                q[h][4] = b.x; q[h][5] = b.y; q[h][6] = b.z; q[h][7] = b.w;
            }
            for (int k1 = 0; k1 < KQ_NB; k1 += KQ_KB) {
                uint32_t w0[KQ_KB], w1[KQ_KB], w2[KQ_KB];
                float d[KQ_KB], s[NS];
#pragma unroll
                for (int k = 0; k < KQ_KB; ++k) {
                    kq_load(K + rows[min(k0 + k1 + k, n - 1)]*nb11, lane, w0[k], w1[k], w2[k], d[k]);
                }
#pragma unroll
                for (int k = 0; k < KQ_KB; ++k) {
                    float x[8];
                    kq_decode(x, w0[k], w1[k], w2[k], d[k], sel);
#pragma unroll
                    for (int h = 0; h < KQ_HW; ++h) {
                        float t = q[h][0]*x[0];
#pragma unroll
                        for (int i = 1; i < 8; ++i) {
                            t += q[h][i]*x[i];
                        }
                        s[k*KQ_HW + h] = t;
                    }
                }
                kq_scatter<NS/2>(s, lane);
#pragma unroll
                for (int o = NS; o < 32; o <<= 1) {
                    s[0] += __shfl_xor(s[0], o);
                }
                if (lane < NS) {
                    P[hg][k1 + lane/KQ_HW][lane % KQ_HW] = s[0];
                }
            }
        }
        // softmax over the batch, one cell per lane
        {
            const float4 v4 = *(const float4 *) P[hg][lane];
            float v[4] = { v4.x, v4.y, v4.z, v4.w };
            const bool live = k0 + lane < n;
#pragma unroll
            for (int h = 0; h < KQ_HW; ++h) {
                float m = live ? v[h] : -1e30f;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    m = fmaxf(m, __shfl_xor(m, o));
                }
                m = fmaxf(m, mx[h]);
                const float r = expf(mx[h] - m);
                mx[h] = m;
                float p = live ? expf(v[h] - m) : 0.0f;
                v[h] = p;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    p += __shfl_xor(p, o);
                }
                sm[h] = sm[h]*r + p;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[h][i] *= r;
                }
            }
            *(float4 *) P[hg][lane] = make_float4(v[0], v[1], v[2], v[3]);
        }
        for (int k1 = 0; k1 < KQ_NB && k0 + k1 < n; k1 += KQ_KB) {
            uint32_t w0[KQ_KB], w1[KQ_KB], w2[KQ_KB];
            float d[KQ_KB];
#pragma unroll
            for (int k = 0; k < KQ_KB; ++k) {
                kq_load(V + rows[min(k0 + k1 + k, n - 1)]*nb21, lane, w0[k], w1[k], w2[k], d[k]);
            }
#pragma unroll
            for (int k = 0; k < KQ_KB; ++k) {
                float x[8];
                kq_decode(x, w0[k], w1[k], w2[k], d[k], sel);
                const float4 p = *(const float4 *) P[hg][k1 + k];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[0][i] += p.x*x[i];
                    acc[1][i] += p.y*x[i];
                    acc[2][i] += p.z*x[i];
                    acc[3][i] += p.w*x[i];
                }
            }
        }
    }

    // 2 float4 per lane and head
    dst += hg*KQ_HW*KQ_D;
#pragma unroll
    for (int h = 0; h < KQ_HW; ++h) {
        const float f = 1.0f/sm[h];
        float4 * o = (float4 *) (dst + h*KQ_D + lane*8);
        o[0] = make_float4(acc[h][0]*f, acc[h][1]*f, acc[h][2]*f, acc[h][3]*f);
        o[1] = make_float4(acc[h][4]*f, acc[h][5]*f, acc[h][6]*f, acc[h][7]*f);
    }
}

