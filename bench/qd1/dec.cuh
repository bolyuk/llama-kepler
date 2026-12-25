#pragma once
#include "prod.cuh"
static constexpr int KD_NB = 64; // most cells per block

// Attention of one query over a part of its cell list (decode): as kepler_qsa_pp_q8_0, but the cells are split over many blocks and
// each block leaves its unnormalised sums with their maximum and total; kepler_qsa_dec_sum puts them together
template <int MINB>
static __global__ void __launch_bounds__(64, MINB) kepler_qsa_dec_q8_0(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V, const int * __restrict__ rows,
        float * __restrict__ part, float2 * __restrict__ meta, const float scale, const int cap, const int n_kv_head, const int n_split,
        const int64_t nb02, const int64_t nb03, const int64_t nb11, const int64_t nb12, const int64_t nb22) {
    constexpr int NT = 32*KQ_NH/KQ_HW;
    constexpr int NS = KQ_KB*KQ_HW;

    __shared__ float A[KQ_NH][KQ_D];
    __shared__ float P[KQ_NH/4][KD_NB][4];
    __shared__ int   R[KD_NB];

    const int lane  = threadIdx.x & 31;
    const int hg    = threadIdx.x >> 5;
    const int qk    = blockIdx.x / n_split, split = blockIdx.x - qk*n_split;
    const int token = qk / n_kv_head, kvh = qk - token*n_kv_head;

    Q    += token*nb03 + kvh*KQ_NH*nb02;
    K    += kvh*nb12;
    V    += kvh*nb22;
    rows += (int64_t) token*(cap + 1);

    const int n  = rows[cap];
    const int ng = (n + KQ_KB - 1)/KQ_KB;                       // groups of cells in the list
    const int k0 = KQ_KB*(ng*split/n_split);
    const int nk = KQ_KB*(ng*(split + 1)/n_split) - k0;         // of this block, a multiple of KQ_KB
    const int nv = min(nk, n - k0);                             // without the padding

    for (int i = threadIdx.x; i < KQ_NH*KQ_D/4; i += NT) {
        float4 q = __ldg((const float4 *) (Q + (i/(KQ_D/4))*nb02) + i % (KQ_D/4));
        q.x *= scale; q.y *= scale; q.z *= scale; q.w *= scale;
        ((float4 *) A)[i] = q;
    }
    if (nv > 0) {
        R[threadIdx.x] = __ldg(rows + k0 + min((int) threadIdx.x, nv - 1))*(int) nb11;
    }
    __syncthreads();

    const int sel = ((lane >> 2) & 1) ? 0x3210 : 0x5432;

    float mx[KQ_HW];
    float sm[KQ_HW];
#pragma unroll
    for (int h = 0; h < KQ_HW; ++h) {
        mx[h] = -1e30f;
        sm[h] = 0.0f;
    }
    float acc[KQ_HW][8];
    if (nv > 0) {
        uint32_t w0[KQ_KB], w1[KQ_KB], w2[KQ_KB];
        float d[KQ_KB];
#pragma unroll
        for (int k = 0; k < KQ_KB; ++k) {
            kq_load(K + R[k], lane, w0[k], w1[k], w2[k], d[k]);
        }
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
            for (int k1 = 0; k1 < nk; k1 += KQ_KB) {
                float s[NS];
                const bool same = k1 + KQ_KB < nk;
                const char * base = same ? K : V;
                const int * off = R + (same ? k1 + KQ_KB : 0);
#pragma unroll
                for (int k = 0; k < KQ_KB; ++k) {
                    float x[8];
                    kq_decode(x, w0[k], w1[k], w2[k], d[k], sel);
                    kq_load(base + off[k], lane, w0[k], w1[k], w2[k], d[k]);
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
        // softmax over the cells of the block, two per lane
        {
            const float4 a4 = *(const float4 *) P[hg][lane], b4 = *(const float4 *) P[hg][lane + 32];
            float a[4] = { a4.x, a4.y, a4.z, a4.w }, b[4] = { b4.x, b4.y, b4.z, b4.w };
            const bool la = lane < nv, lb = lane + 32 < nv;
#pragma unroll
            for (int h = 0; h < KQ_HW; ++h) {
                float m = fmaxf(la ? a[h] : -1e30f, lb ? b[h] : -1e30f);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    m = fmaxf(m, __shfl_xor(m, o));
                }
                mx[h] = m;
                a[h] = la ? expf(a[h] - m) : 0.0f;
                b[h] = lb ? expf(b[h] - m) : 0.0f;
                float p = a[h] + b[h];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    p += __shfl_xor(p, o);
                }
                sm[h] = p;
            }
            *(float4 *) P[hg][lane] = make_float4(a[0], a[1], a[2], a[3]);
            if (nk > 32) {
                *(float4 *) P[hg][lane + 32] = make_float4(b[0], b[1], b[2], b[3]);
            }
        }
#pragma unroll
        for (int h = 0; h < KQ_HW; ++h) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[h][i] = 0.0f;
            }
        }
        for (int k1 = 0; k1 < nk; k1 += KQ_KB) {
            const int * off = R + min(k1 + KQ_KB, nk - KQ_KB); // the last group is loaded twice, a hit
#pragma unroll
            for (int k = 0; k < KQ_KB; ++k) {
                float x[8];
                kq_decode(x, w0[k], w1[k], w2[k], d[k], sel);
                kq_load(V + off[k], lane, w0[k], w1[k], w2[k], d[k]);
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
        // rows of 256 floats: query, head, split
#pragma unroll
        for (int h = 0; h < KQ_HW; ++h) {
            float4 * o = (float4 *) (part + ((int64_t) (qk*KQ_NH + hg*KQ_HW + h)*n_split + split)*KQ_D + lane*8);
            o[0] = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
            o[1] = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
        }
    }
    if (lane < KQ_HW) {
        float m = mx[0], s = sm[0];
#pragma unroll
        for (int h = 1; h < KQ_HW; ++h) {
            if (lane == h) { m = mx[h]; s = sm[h]; }
        }
        meta[(qk*KQ_NH + hg*KQ_HW + lane)*n_split + split] = make_float2(m, s);
    }
}

// one block per query and head, one float4 of the output per thread
static __global__ void __launch_bounds__(64, 8) kepler_qsa_dec_sum(const float * __restrict__ part, const float2 * __restrict__ meta, float * __restrict__ dst, const int n_split) {
    __shared__ float W[256];
    __shared__ float M[64], S[64];
    const int t = threadIdx.x;
    part += (int64_t) blockIdx.x*n_split*KQ_D;
    meta += blockIdx.x*n_split;
    float m = -1e30f;
    for (int i = t; i < n_split; i += 64) {
        m = fmaxf(m, meta[i].x);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
    if ((t & 31) == 0) M[t >> 5] = m;
    __syncthreads();
    m = fmaxf(M[0], M[1]);
    float s = 0.0f;
    for (int i = t; i < n_split; i += 64) {
        const float2 v = meta[i];
        const float w = v.y > 0.0f ? expf(v.x - m) : 0.0f;
        W[i] = w;
        s += w*v.y;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o);
    if ((t & 31) == 0) S[t >> 5] = s;
    __syncthreads();
    const float f = 1.0f/(S[0] + S[1]);
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int i = 0;
    for (; i + 4 <= n_split; i += 4) {
        float4 v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = __ldg((const float4 *) (part + (int64_t) (i + k)*KQ_D) + t);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float w = W[i + k];
            if (w > 0.0f) { a.x += w*v[k].x; a.y += w*v[k].y; a.z += w*v[k].z; a.w += w*v[k].w; }
        }
    }
    for (; i < n_split; ++i) {
        const float4 v = __ldg((const float4 *) (part + (int64_t) i*KQ_D) + t);
        const float w = W[i];
        if (w > 0.0f) { a.x += w*v.x; a.y += w*v.y; a.z += w*v.z; a.w += w*v.w; }
    }
    ((float4 *) (dst + (int64_t) blockIdx.x*KQ_D))[t] = make_float4(a.x*f, a.y*f, a.z*f, a.w*f);
}
