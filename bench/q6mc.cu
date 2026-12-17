// lm_head q6_K GEMV with NC = 1..4 columns (MTP verify), one card's half of Qwen4's vocab: 124160 x 2048.
// Baselines copied verbatim from kepler-gemv.cu (st NC=1, st2 NC=2, mc NC=2..4) + new kernels; time + max diff.
// build: nvcc -O3 -arch=sm_35 -o q6mc q6mc.cu ; run: CUDA_VISIBLE_DEVICES=<d> ./q6mc
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define QK_K 256
#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while (0)
static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, 32);
    return x;
}
struct kg_args {
    const char    * W;          // src0 data
    const char    * W2;         // GLU fusion: gate weights (same layout as W = up), else nullptr
    const float   * x;          // src1 data
    float         * y;          // dst data
    const int32_t * ids;        // nullptr for mul_mat
    int64_t row_stride;         // bytes between rows of src0
    int64_t s_expert;           // bytes between experts of src0
    int64_t s_x_slot, s_x_tok;  // floats
    int64_t s_y_slot, s_y_tok;  // floats
    int64_t ids_s0, ids_s1;     // int32 elements
    int nrows, nb, n_used, ne11;
    // q8_0 MUL_MAT epilogue fusion (SCALE + SILU of a leading view, Qwen4 hc_*_down_inject): y = out_scale * W x,
    // y_silu[i] = silu(y[i]) for i < n_silu
    bool    fused_out;
    float   out_scale;
    float * y_silu;
    int     n_silu;
    int64_t s_silu_tok; // floats between the y_silu columns (NC > 1)
    // MoE tail (kg_moe_tail_req): GLU extra block -> gd_out[c] = sigmoid(gd_w . x_c)
    const float * gd_w;
    float *       gd_out;
    int           gd_n;
    // q8r_narrow epilogue: t_dst[c*t_sd + row] = sum_e (t_experts * t_escale) * t_weights + y_row * t_g[c]
    const float * t_experts;
    const float * t_escale;
    const float * t_weights;
    const float * t_g;
    float *       t_dst;
    int           t_ne;
    int64_t       t_sd;
};

// returns false for a skipped expert (negative id): its rows of the result are zero
static __device__ __forceinline__ bool kg_channel(const kg_args & a, const char * & W, const float * & x, float * & y,
        const char ** W2 = nullptr) {
    const int c = blockIdx.y;
    const int e = c % a.n_used, t = c / a.n_used;
    const int expert = a.ids ? a.ids[e*a.ids_s0 + t*a.ids_s1] : 0;
    W = a.W + expert*a.s_expert;
    if (W2) {
        *W2 = a.W2 + expert*a.s_expert;
    }
    x = a.x + (e % a.ne11)*a.s_x_slot + t*a.s_x_tok;
    y = a.y + e*a.s_y_slot + t*a.s_y_tok;
    return expert >= 0;
}
#define KG_B2F(t, k) __int_as_float(__byte_perm((t), 0x3F000000u, 0x7044u | ((k) << 8)))  // 0.5 + byte/256
// 0.5 + byte/65536 for any byte value (KG_B2F puts the byte next to the exponent: only bytes < 128 there).
// One PRMT (64/clk/SMX on Kepler) instead of an I2F (32/clk/SMX); the 0.5 offset is removed with sum(x).
#define KG_B2F16(t, k) __int_as_float(__byte_perm((t), 0x3F000000u, 0x7404u | ((k) << 4)))

// aligned 32-bit word at p (p is 4-aligned if M2 == false, 2-aligned otherwise)
template <bool M2>
static __device__ __forceinline__ uint32_t kg_ldw(const char * p) {
    if (!M2) {
        return __ldg((const uint32_t *) p);
    }
    const uint32_t * a = (const uint32_t *) (p - 2);
    return __byte_perm(__ldg(a), __ldg(a + 1), 0x5432);
}

// lanes 0..15: block ib, lanes 16..31: block ib+2 (same parity -> same alignment for the whole warp)
// within 16 lanes: n = half (128 weights), l = 4*(lane&7): 16 weights per lane
template <int R, bool M2>
static __device__ __forceinline__ void kg_q6_step(const char * __restrict__ W, const float * __restrict__ x, float * acc,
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
        const uint32_t qlo = kg_ldw<M2>(b + 64*n + l);
        const uint32_t qhi = kg_ldw<M2>(b + 64*n + 32 + l);
        const uint32_t qh  = kg_ldw<M2>(b + 128 + 32*n + l);
        const float d = __half2float(__ushort_as_half(__ldg((const unsigned short *) (b + 208))));
        const uint32_t v1 = (qlo & 0x0F0F0F0Fu)        | ((qh << 4) & 0x30303030u);
        const uint32_t v2 = (qhi & 0x0F0F0F0Fu)        | ((qh << 2) & 0x30303030u);
        const uint32_t v3 = ((qlo >> 4) & 0x0F0F0F0Fu) | ( qh       & 0x30303030u);
        const uint32_t v4 = ((qhi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
        float a1 = KG_B2F(v1,0)*x0.x; a1 = fmaf(KG_B2F(v1,1), x0.y, a1); a1 = fmaf(KG_B2F(v1,2), x0.z, a1); a1 = fmaf(KG_B2F(v1,3), x0.w, a1);
        float a2 = KG_B2F(v2,0)*x1.x; a2 = fmaf(KG_B2F(v2,1), x1.y, a2); a2 = fmaf(KG_B2F(v2,2), x1.z, a2); a2 = fmaf(KG_B2F(v2,3), x1.w, a2);
        float a3 = KG_B2F(v3,0)*x2.x; a3 = fmaf(KG_B2F(v3,1), x2.y, a3); a3 = fmaf(KG_B2F(v3,2), x2.z, a3); a3 = fmaf(KG_B2F(v3,3), x2.w, a3);
        float a4 = KG_B2F(v4,0)*x3.x; a4 = fmaf(KG_B2F(v4,1), x3.y, a4); a4 = fmaf(KG_B2F(v4,2), x3.z, a4); a4 = fmaf(KG_B2F(v4,3), x3.w, a4);
        // scales sc[8n + is + {0,2,4,6}]: bytes is, is+2 of word 8n+0..3 and is, is+2 of word 8n+4..7 (is in {0,1})
        const uint32_t sa = kg_ldw<M2>(b + 192 + 8*n), sb = kg_ldw<M2>(b + 192 + 8*n + 4);
        const float c1 = (float) (int8_t) (sa >> (8*is)),       c2 = (float) (int8_t) (sa >> (8*(is+2)));
        const float c3 = (float) (int8_t) (sb >> (8*is)),       c4 = (float) (int8_t) (sb >> (8*(is+2)));
        // sum (v-32) x = 256*(sum f x) - 160*sum x   with f = 0.5 + v/256
        acc[r] = fmaf(d, c1*fmaf(256.f, a1, -160.f*s0) + c2*fmaf(256.f, a2, -160.f*s1)
                       + c3*fmaf(256.f, a3, -160.f*s2) + c4*fmaf(256.f, a4, -160.f*s3), acc[r]);
    }
}


// q6_K (210-byte blocks: every other block is only 2-byte aligned). Lanes 0..15 take block ib, lanes 16..31 block ib+2,
// so one warp step always has a single alignment (no divergence); misaligned words are funneled with __byte_perm.
// Weight byte v = ql nibble | qh 2 bits << 4 becomes 0.5 + v/256 like in q4_K; sum((v-32)*x) = 256*sum(f*x) - 160*sum(x).
template <int R, int NW, int MINB>
static __global__ void __launch_bounds__(NW*32, MINB) kepler_gemv_q6_K(
        const kg_args a) {
    const char * W; const float * x; float * y;
    const bool active = kg_channel(a, W, x, y);
    const int nrows = a.nrows, nb = a.nb;
    const int64_t row_stride = a.row_stride;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x*NW + threadIdx.x/32) * R;
    if (row0 >= nrows) {
        return;
    }
    if (!active) {
        if (lane < R && row0 + lane < nrows) {
            y[row0 + lane] = 0.0f;
        }
        return;
    }
    const int half16 = lane >> 4, n = (lane >> 3) & 1, l = 4*(lane & 7);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }
    for (int base = 0; base < nb; base += 4) {
        const int ib = base + 2*half16;
        if (ib < nb) {
            kg_q6_step<R, false>(W, x, acc, row0, nrows, row_stride, ib,     n, l);
            kg_q6_step<R, true >(W, x, acc, row0, nrows, row_stride, ib + 1, n, l); // nb is even
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            y[row0 + r] = v;
        }
    }
}

// q6_K, rows of nb % 8 == 0 blocks (16-byte aligned): a warp copies 8 blocks (1680 B) of one row into shared memory
// with 4 LDG.128 and decodes from there. The per-word path above needs 6 LDG.32 per row and block (11 for the
// 2-byte aligned odd blocks), and that load count, not the math, capped it at ~150 GB/s on the K40c (loads alone,
// without any decode, ran at 180 GB/s). x of the 8 blocks stays in registers for the warp's RPW rows; the next row is
// prefetched into registers while the current one is decoded. Needs 8-byte shared memory banks: the four 8-lane
// groups read 8-word runs at word offsets 0/16/105/121, which collide in 4-byte bank mode (+8%).
// Lanes 0..15 decode blocks 0,1,4,5 and lanes 16..31 blocks 2,3,6,7 of the chunk (same parity -> same alignment).
template <bool M2>
static __device__ __forceinline__ uint32_t kg_lds(const char * p) {
    if (!M2) {
        return *(const uint32_t *) p;
    }
    const uint32_t * a = (const uint32_t *) (p - 2);
    return __byte_perm(a[0], a[1], 0x5432);
}

template <bool M2>
static __device__ __forceinline__ float kg_q6_sdec(const char * b, const float4 * xv, const float * sx, const int n,
        const int l) {
    const int is = l >> 4;
    const uint32_t qlo = kg_lds<M2>(b + 64*n + l);
    const uint32_t qhi = kg_lds<M2>(b + 64*n + 32 + l);
    const uint32_t qh  = kg_lds<M2>(b + 128 + 32*n + l);
    const float d = __half2float(__ushort_as_half(*(const unsigned short *) (b + 208)));
    const uint32_t sa = kg_lds<M2>(b + 192 + 8*n), sb = kg_lds<M2>(b + 192 + 8*n + 4);
    const uint32_t v1 = (qlo & 0x0F0F0F0Fu)        | ((qh << 4) & 0x30303030u);
    const uint32_t v2 = (qhi & 0x0F0F0F0Fu)        | ((qh << 2) & 0x30303030u);
    const uint32_t v3 = ((qlo >> 4) & 0x0F0F0F0Fu) | ( qh       & 0x30303030u);
    const uint32_t v4 = ((qhi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
    float a1 = KG_B2F(v1,0)*xv[0].x; a1 = fmaf(KG_B2F(v1,1), xv[0].y, a1); a1 = fmaf(KG_B2F(v1,2), xv[0].z, a1); a1 = fmaf(KG_B2F(v1,3), xv[0].w, a1);
    float a2 = KG_B2F(v2,0)*xv[1].x; a2 = fmaf(KG_B2F(v2,1), xv[1].y, a2); a2 = fmaf(KG_B2F(v2,2), xv[1].z, a2); a2 = fmaf(KG_B2F(v2,3), xv[1].w, a2);
    float a3 = KG_B2F(v3,0)*xv[2].x; a3 = fmaf(KG_B2F(v3,1), xv[2].y, a3); a3 = fmaf(KG_B2F(v3,2), xv[2].z, a3); a3 = fmaf(KG_B2F(v3,3), xv[2].w, a3);
    float a4 = KG_B2F(v4,0)*xv[3].x; a4 = fmaf(KG_B2F(v4,1), xv[3].y, a4); a4 = fmaf(KG_B2F(v4,2), xv[3].z, a4); a4 = fmaf(KG_B2F(v4,3), xv[3].w, a4);
    const float c1 = (float) (int8_t) (sa >> (8*is)), c2 = (float) (int8_t) (sa >> (8*(is+2)));
    const float c3 = (float) (int8_t) (sb >> (8*is)), c4 = (float) (int8_t) (sb >> (8*(is+2)));
    // sx = -160 * sum x of the 4 weights: sum (v-32) x = 256*(sum f x) - 160*sum x
    return d*(c1*fmaf(256.f, a1, sx[0]) + c2*fmaf(256.f, a2, sx[1]) + c3*fmaf(256.f, a3, sx[2]) + c4*fmaf(256.f, a4, sx[3]));
}

template <int NW, int MINB, int RPW>
static __global__ void __launch_bounds__(NW*32, MINB) kepler_gemv_q6_K_st(const kg_args a) {
    __shared__ uint4 sm_all[NW][105];
    const char * W; const float * x; float * y;
    const bool active = kg_channel(a, W, x, y);
    const int nrows = a.nrows, nb = a.nb;
    const int64_t row_stride = a.row_stride;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int row0 = (blockIdx.x*NW + warp) * RPW;
    if (row0 >= nrows) {
        return;
    }
    if (!active) {
        if (lane < RPW && row0 + lane < nrows) {
            y[row0 + lane] = 0.0f;
        }
        return;
    }
    uint4 * sm = sm_all[warp];
    const char * smc = (const char *) sm;
    const int half16 = lane >> 4, n = (lane >> 3) & 1, l = 4*(lane & 7);
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = 0.0f;
    }
    for (int c = 0; c < nb; c += 8) {
        float4 xv[4][4];
        float  sx[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int jb = 2*half16 + (k & 1) + 4*(k >> 1);
            const float4 * xp = (const float4 *) (x + (c + jb)*QK_K + 128*n + l);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xv[k][i] = __ldg(xp + 8*i);
                sx[k][i] = -160.f*((xv[k][i].x + xv[k][i].y) + (xv[k][i].z + xv[k][i].w));
            }
        }
        uint4 pf[4];
        auto load = [&](const int r) {
            const uint4 * src = (const uint4 *) (W + (int64_t) min(row0 + r, nrows - 1)*row_stride + (int64_t) c*210);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (lane + 32*i < 105) {
                    pf[i] = __ldg(src + lane + 32*i);
                }
            }
        };
        load(0);
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (lane + 32*i < 105) {
                    sm[lane + 32*i] = pf[i];
                }
            }
            __syncwarp();
            if (r + 1 < RPW) {
                load(r + 1);
            }
            float t = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int jb = 2*half16 + (k & 1) + 4*(k >> 1);
                t += (k & 1) ? kg_q6_sdec<true >(smc + jb*210, xv[k], sx[k], n, l)
                             : kg_q6_sdec<false>(smc + jb*210, xv[k], sx[k], n, l);
            }
            acc[r] += t;
            __syncwarp();
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            y[row0 + r] = v;
        }
    }
}

template <int NW, int MINB, int RPW>
static void kg_launch_q6_K_st(const kg_args & a, const int channels, cudaStream_t stream) {
    static bool bank8 = false;
    if (!bank8) {
        CUDA_CHECK(cudaFuncSetSharedMemConfig(kepler_gemv_q6_K_st<NW, MINB, RPW>, cudaSharedMemBankSizeEightByte));
        bank8 = true;
    }
    const dim3 grid(((a.nrows + RPW - 1)/RPW + NW - 1) / NW, channels);
    kepler_gemv_q6_K_st<NW, MINB, RPW><<<grid, NW*32, 0, stream>>>(a);
}

// two columns of x (MTP verification, lm_head): the decode of each weight is shared, both x stay in registers
template <bool M2>
static __device__ __forceinline__ void kg_q6_sdec2(const char * b, const float4 * xv0, const float * sx0,
        const float4 * xv1, const float * sx1, const int n, const int l, float & o0, float & o1) {
    const int is = l >> 4;
    const uint32_t qlo = kg_lds<M2>(b + 64*n + l);
    const uint32_t qhi = kg_lds<M2>(b + 64*n + 32 + l);
    const uint32_t qh  = kg_lds<M2>(b + 128 + 32*n + l);
    const float d = __half2float(__ushort_as_half(*(const unsigned short *) (b + 208)));
    const uint32_t sa = kg_lds<M2>(b + 192 + 8*n), sb = kg_lds<M2>(b + 192 + 8*n + 4);
    const uint32_t v[4] = {
        (qlo & 0x0F0F0F0Fu)        | ((qh << 4) & 0x30303030u),
        (qhi & 0x0F0F0F0Fu)        | ((qh << 2) & 0x30303030u),
        ((qlo >> 4) & 0x0F0F0F0Fu) | ( qh       & 0x30303030u),
        ((qhi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u)};
    const float c[4] = {(float) (int8_t) (sa >> (8*is)), (float) (int8_t) (sa >> (8*(is+2))),
                        (float) (int8_t) (sb >> (8*is)), (float) (int8_t) (sb >> (8*(is+2)))};
    float r0 = 0.0f, r1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float f0 = KG_B2F(v[k], 0), f1 = KG_B2F(v[k], 1), f2 = KG_B2F(v[k], 2), f3 = KG_B2F(v[k], 3);
        float a0 = f0*xv0[k].x; a0 = fmaf(f1, xv0[k].y, a0); a0 = fmaf(f2, xv0[k].z, a0); a0 = fmaf(f3, xv0[k].w, a0);
        float a1 = f0*xv1[k].x; a1 = fmaf(f1, xv1[k].y, a1); a1 = fmaf(f2, xv1[k].z, a1); a1 = fmaf(f3, xv1[k].w, a1);
        r0 = fmaf(c[k], fmaf(256.f, a0, sx0[k]), r0);
        r1 = fmaf(c[k], fmaf(256.f, a1, sx1[k]), r1);
    }
    o0 = d*r0; o1 = d*r1;
}

template <int NW, int MINB, int RPW>
static __global__ void __launch_bounds__(NW*32, MINB) kepler_gemv_q6_K_st2(const kg_args a) {
    __shared__ uint4 sm_all[NW][105];
    const char * W = a.W; const float * x = a.x; float * y = a.y;
    const int nrows = a.nrows, nb = a.nb;
    const int64_t row_stride = a.row_stride;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int row0 = (blockIdx.x*NW + warp) * RPW;
    if (row0 >= nrows) {
        return;
    }
    uint4 * sm = sm_all[warp];
    const char * smc = (const char *) sm;
    const int half16 = lane >> 4, n = (lane >> 3) & 1, l = 4*(lane & 7);
    float acc[RPW][2];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r][0] = acc[r][1] = 0.0f;
    }
    for (int c = 0; c < nb; c += 8) {
        float4 xv[2][4][4];
        float  sx[2][4][4];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int jb = 2*half16 + (k & 1) + 4*(k >> 1);
                const float4 * xp = (const float4 *) (x + t*a.s_x_tok + (c + jb)*QK_K + 128*n + l);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    xv[t][k][i] = __ldg(xp + 8*i);
                    sx[t][k][i] = -160.f*((xv[t][k][i].x + xv[t][k][i].y) + (xv[t][k][i].z + xv[t][k][i].w));
                }
            }
        }
        uint4 pf[4];
        auto load = [&](const int r) {
            const uint4 * src = (const uint4 *) (W + (int64_t) min(row0 + r, nrows - 1)*row_stride + (int64_t) c*210);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (lane + 32*i < 105) {
                    pf[i] = __ldg(src + lane + 32*i);
                }
            }
        };
        load(0);
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (lane + 32*i < 105) {
                    sm[lane + 32*i] = pf[i];
                }
            }
            __syncwarp();
            if (r + 1 < RPW) {
                load(r + 1);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int jb = 2*half16 + (k & 1) + 4*(k >> 1);
                float o0, o1;
                if (k & 1) {
                    kg_q6_sdec2<true >(smc + jb*210, xv[0][k], sx[0][k], xv[1][k], sx[1][k], n, l, o0, o1);
                } else {
                    kg_q6_sdec2<false>(smc + jb*210, xv[0][k], sx[0][k], xv[1][k], sx[1][k], n, l, o0, o1);
                }
                acc[r][0] += o0; acc[r][1] += o1;
            }
            __syncwarp();
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const float v = warp_reduce_sum(acc[r][t]);
            if (lane == 0 && row0 + r < nrows) {
                y[t*a.s_y_tok + row0 + r] = v;
            }
        }
    }
}

template <int NW, int MINB, int RPW>
static void kg_launch_q6_K_st2(const kg_args & a, cudaStream_t stream) {
    static bool bank8 = false;
    if (!bank8) {
        CUDA_CHECK(cudaFuncSetSharedMemConfig(kepler_gemv_q6_K_st2<NW, MINB, RPW>, cudaSharedMemBankSizeEightByte));
        bank8 = true;
    }
    const dim3 grid(((a.nrows + RPW - 1)/RPW + NW - 1) / NW);
    kepler_gemv_q6_K_st2<NW, MINB, RPW><<<grid, NW*32, 0, stream>>>(a);
}

// rows per warp by row count (K40c: 248320 -> 8, 4096..12288 -> 4 / 2, 1024 -> 1); rows < 1024 use 4-warp blocks
// MAXRPW caps rows per warp (RPW >= 4 spills below ~126 registers)
template <int NW, int MINB, int MAXRPW = 8>
static void kg_q6_K_st_rpw(const kg_args & a, const int channels, cudaStream_t stream) {
    if (a.nrows >= 65536) {
        kg_launch_q6_K_st<NW, MINB, MAXRPW>(a, channels, stream);
    } else if (a.nrows >= 8192) {
        kg_launch_q6_K_st<NW, MINB, (MAXRPW < 4 ? MAXRPW : 4)>(a, channels, stream);
    } else if (a.nrows >= 2048) {
        kg_launch_q6_K_st<NW, MINB, 2>(a, channels, stream);
    } else {
        kg_launch_q6_K_st<NW, MINB, 1>(a, channels, stream);
    }
}

// (NW, MINB) of the staged q6_K kernel, see kg_q45_cfg for why cc 3.5 differs; KG_Q6_CFG overrides (tuning)
static int kg_q6_cfg(const int cc) {
    static const int env = getenv("KG_Q6_CFG") ? atoi(getenv("KG_Q6_CFG")) : -1;
    if (env >= 0) {
        return env;
    }
    return cc == 350 ? 0 : 0;
}

// q6_K with NC = 2..4 columns (plain mul_mat, e.g. lm_head over the draft tokens of speculative decoding): the x
// loads are coalesced here, so x of every column stays in registers; each row's 16 weights per step are converted once.
template <int R, bool M2, int NC>
static __device__ __forceinline__ void kg_q6_step_mc(const char * __restrict__ W, const float * __restrict__ x,
        const int64_t sx, float (*acc)[NC], const int row0, const int nrows, const int64_t row_stride, const int ib,
        const int n, const int l) {
    float4 xv[NC][4];
    float  sx4[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 * xp = (const float4 *) (x + c*sx + ib*QK_K + 128*n + l);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xv[c][i]  = __ldg(xp + 8*i);
            sx4[c][i] = (xv[c][i].x + xv[c][i].y) + (xv[c][i].z + xv[c][i].w);
        }
    }
    const int is = l >> 4;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, nrows - 1);
        const char * b = W + row*row_stride + (int64_t) ib*210;
        const uint32_t qlo = kg_ldw<M2>(b + 64*n + l);
        const uint32_t qhi = kg_ldw<M2>(b + 64*n + 32 + l);
        const uint32_t qh  = kg_ldw<M2>(b + 128 + 32*n + l);
        const float d = __half2float(__ushort_as_half(__ldg((const unsigned short *) (b + 208))));
        uint32_t v[4];
        v[0] = (qlo & 0x0F0F0F0Fu)        | ((qh << 4) & 0x30303030u);
        v[1] = (qhi & 0x0F0F0F0Fu)        | ((qh << 2) & 0x30303030u);
        v[2] = ((qlo >> 4) & 0x0F0F0F0Fu) | ( qh       & 0x30303030u);
        v[3] = ((qhi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
        float f[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[i][0] = KG_B2F(v[i], 0); f[i][1] = KG_B2F(v[i], 1); f[i][2] = KG_B2F(v[i], 2); f[i][3] = KG_B2F(v[i], 3);
        }
        const uint32_t sa = kg_ldw<M2>(b + 192 + 8*n), sb = kg_ldw<M2>(b + 192 + 8*n + 4);
        const float cs[4] = {(float) (int8_t) (sa >> (8*is)), (float) (int8_t) (sa >> (8*(is+2))),
                             (float) (int8_t) (sb >> (8*is)), (float) (int8_t) (sb >> (8*(is+2)))};
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float t = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float ai = f[i][0]*xv[c][i].x;
                ai = fmaf(f[i][1], xv[c][i].y, ai); ai = fmaf(f[i][2], xv[c][i].z, ai); ai = fmaf(f[i][3], xv[c][i].w, ai);
                t = fmaf(cs[i], fmaf(256.f, ai, -160.f*sx4[c][i]), t);
            }
            acc[r][c] = fmaf(d, t, acc[r][c]);
        }
    }
}

template <int R, int NW, int MINB, int NC>
static __global__ void __launch_bounds__(NW*32, MINB) kepler_gemv_q6_K_mc(const kg_args a) {
    const char * W = a.W; const float * x = a.x; float * y = a.y;
    const int nrows = a.nrows, nb = a.nb;
    const int64_t row_stride = a.row_stride;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x*NW + threadIdx.x/32) * R;
    if (row0 >= nrows) {
        return;
    }
    const int half16 = lane >> 4, n = (lane >> 3) & 1, l = 4*(lane & 7);
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            acc[r][c] = 0.0f;
        }
    }
    for (int base = 0; base < nb; base += 4) {
        const int ib = base + 2*half16;
        if (ib < nb) {
            kg_q6_step_mc<R, false, NC>(W, x, a.s_x_tok, acc, row0, nrows, row_stride, ib,     n, l);
            kg_q6_step_mc<R, true,  NC>(W, x, a.s_x_tok, acc, row0, nrows, row_stride, ib + 1, n, l);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = warp_reduce_sum(acc[r][c]);
            if (lane == 0 && row0 + r < nrows) {
                y[c*a.s_y_tok + row0 + r] = v;
            }
        }
    }
}

// ---- kq: K split over the 4 warps of a CTA (lm_head, nb == 8) ----------------------------------------------------
// Warp q decodes blocks q and q+4 of every row (lanes 0..15 / 16..31; same parity -> one alignment per warp), so a
// lane keeps only its block's x: 16 floats + 4 sums per column (st2: 64 + 16 per column -> 246 registers, 8 warps per
// SM on the K40m). CTAs are persistent over groups of RPW rows; per group the RPW*NC partials of every lane are
// folded across the warp with a butterfly (V-1 + log2(32/V) shuffles for V values instead of 5*V), then the 4 warps'
// totals are added in shared memory (double-buffered, one barrier per group).
template <bool M2, int NC>
static __device__ __forceinline__ void kq_dec(const char * b, const float4 (*xv)[4], const float (*sx)[4], const int n,
        const int l, float * o) {
    const int is = l >> 4;
    const uint32_t qlo = kg_lds<M2>(b + 64*n + l);
    const uint32_t qhi = kg_lds<M2>(b + 64*n + 32 + l);
    const uint32_t qh  = kg_lds<M2>(b + 128 + 32*n + l);
    const float d = __half2float(__ushort_as_half(*(const unsigned short *) (b + 208)));
    const uint32_t sa = kg_lds<M2>(b + 192 + 8*n), sb = kg_lds<M2>(b + 192 + 8*n + 4);
    const uint32_t v[4] = {
        (qlo & 0x0F0F0F0Fu)        | ((qh << 4) & 0x30303030u),
        (qhi & 0x0F0F0F0Fu)        | ((qh << 2) & 0x30303030u),
        ((qlo >> 4) & 0x0F0F0F0Fu) | ( qh       & 0x30303030u),
        ((qhi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u)};
    const float c[4] = {(float) (int8_t) (sa >> (8*is)), (float) (int8_t) (sa >> (8*(is+2))),
                        (float) (int8_t) (sb >> (8*is)), (float) (int8_t) (sb >> (8*(is+2)))};
    float r[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) {
        r[t] = 0.0f;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float f0 = KG_B2F(v[k], 0), f1 = KG_B2F(v[k], 1), f2 = KG_B2F(v[k], 2), f3 = KG_B2F(v[k], 3);
#pragma unroll
        for (int t = 0; t < NC; ++t) {
            float a0 = f0*xv[t][k].x; a0 = fmaf(f1, xv[t][k].y, a0); a0 = fmaf(f2, xv[t][k].z, a0); a0 = fmaf(f3, xv[t][k].w, a0);
            r[t] = fmaf(c[k], fmaf(256.f, a0, sx[t][k]), r[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NC; ++t) {
        o[t] = d*r[t];
    }
}

template <int V> struct kq_pow2 { static constexpr int v = V <= 1 ? 1 : V <= 2 ? 2 : V <= 4 ? 4 : V <= 8 ? 8 : V <= 16 ? 16 : 32; };

// RB rows per step: RB loads per lane in flight, one stage + two __syncwarp per RB rows
template <int NC, int RPW, int RB, int MINB>
static __global__ void __launch_bounds__(128, MINB) kepler_gemv_q6_K_kq(const kg_args a) {
    constexpr int V = RPW*NC, VP = kq_pow2<V>::v; // values per group, padded to a power of two (<= 32)
    static_assert(RPW % RB == 0 && VP <= 32, "");
    __shared__ uint4 stage[4][RB][32];
    __shared__ float red[2][4][VP];
    const int nrows = a.nrows, lane = threadIdx.x & 31, q = threadIdx.x >> 5;
    const int64_t rs = a.row_stride;
    const int hb = lane >> 4, n = (lane >> 3) & 1, l = 4*(lane & 7);
    const int blk = q + 4*hb;                                  // this lane's block of the 8
    const int boff = 210*blk;                                  // its byte offset in the row
    const int ld_lane = lane & 15;                             // lanes 0..13 / 16..29 load one uint4 per row
    const int ld_off = (boff & ~15) + 16*ld_lane;              // 14 x 16 B cover the 210 B block (offset <= 6)
    const bool ld_on = ld_lane < 14;
    const int bpo = 256*hb + (boff & 15);                      // the block in a staged row
    float4 xv[NC][4];
    float  sx[NC][4];
#pragma unroll
    for (int t = 0; t < NC; ++t) {
        const float4 * xp = (const float4 *) (a.x + t*a.s_x_tok + blk*QK_K + 128*n + l);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xv[t][i] = __ldg(xp + 8*i);
            sx[t][i] = -160.f*((xv[t][i].x + xv[t][i].y) + (xv[t][i].z + xv[t][i].w));
        }
    }
    const int ngroups = (nrows + RPW - 1)/RPW;
    int buf = 0;
    uint4 pf[RB];
    auto load = [&](const int row) {
        if (ld_on) {
#pragma unroll
            for (int j = 0; j < RB; ++j) {
                pf[j] = __ldg((const uint4 *) (a.W + (int64_t) min(row + j, nrows - 1)*rs + ld_off));
            }
        }
    };
    if (blockIdx.x < ngroups) {
        load(blockIdx.x*RPW);
    }
    for (int g = blockIdx.x; g < ngroups; g += gridDim.x) {
        const int row0 = g*RPW;
        float acc[VP];
#pragma unroll
        for (int v = 0; v < VP; ++v) {
            acc[v] = 0.0f;
        }
#pragma unroll
        for (int r = 0; r < RPW; r += RB) {
#pragma unroll
            for (int j = 0; j < RB; ++j) {
                stage[q][j][lane] = pf[j];
            }
            __syncwarp();
            if (r + RB < RPW) {
                load(row0 + r + RB);
            } else if (g + gridDim.x < ngroups) {
                load((g + gridDim.x)*RPW);
            }
#pragma unroll
            for (int j = 0; j < RB; ++j) {
                const char * bp = (const char *) stage[q][j] + bpo;
                float o[NC];
                if (q & 1) {
                    kq_dec<true,  NC>(bp, xv, sx, n, l, o);
                } else {
                    kq_dec<false, NC>(bp, xv, sx, n, l, o);
                }
#pragma unroll
                for (int t = 0; t < NC; ++t) {
                    acc[(r + j)*NC + t] = o[t];
                }
            }
            __syncwarp();
        }
        // butterfly: after it, lanes with lane % (32/VP) == 0 hold the warp total of value lane / (32/VP)
        int len = VP;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            if (len > 1) {
                const bool up = lane & o;
                const int h = len >> 1;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (i < h) {
                        const float send = up ? acc[i] : acc[i + h];
                        const float keep = up ? acc[i + h] : acc[i];
                        acc[i] = keep + __shfl_xor_sync(0xffffffff, send, o, 32);
                    }
                }
                len = h;
            } else {
                acc[0] += __shfl_xor_sync(0xffffffff, acc[0], o, 32);
            }
        }
        constexpr int SP = 32/VP;
        if (lane % SP == 0) {
            red[buf][q][lane / SP] = acc[0];
        }
        __syncthreads();
        if (threadIdx.x < V) {
            const int r = threadIdx.x / NC, t = threadIdx.x % NC;
            const float s = (red[buf][0][threadIdx.x] + red[buf][1][threadIdx.x]) + (red[buf][2][threadIdx.x] + red[buf][3][threadIdx.x]);
            if (row0 + r < nrows) {
                a.y[t*a.s_y_tok + row0 + r] = s;
            }
        }
        buf ^= 1;
    }
}

template <int NC, int RPW, int RB, int MINB>
static void kg_launch_q6_K_kq(const kg_args & a, const int nsm, cudaStream_t stream) {
    static bool init = false;
    if (!init) {
        CUDA_CHECK(cudaFuncSetSharedMemConfig(kepler_gemv_q6_K_kq<NC, RPW, RB, MINB>, cudaSharedMemBankSizeEightByte));
        init = true;
    }
    kepler_gemv_q6_K_kq<NC, RPW, RB, MINB><<<nsm*MINB, 128, 0, stream>>>(a);
}

// DRAM floor: every byte of W read once with 128-bit loads
static __global__ void rd_only(const uint4 * w, const size_t n, uint32_t * out) {
    uint32_t a = 0;
    for (size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x*blockDim.x) {
        const uint4 v = __ldg(w + i); a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678u) out[0] = a;
}

static float timeit(void (*f)(const kg_args &), const kg_args & a, int reps = 20) {
    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < 3; ++i) f(a);
    CUDA_CHECK(cudaEventRecord(e0));
    for (int i = 0; i < reps; ++i) f(a);
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaGetLastError());
    return ms*1000/reps;
}

static int g_nc = 1;
static void run_st  (const kg_args & a) { kg_launch_q6_K_st<8, 2, 8>(a, 1, 0); }
static void run_st2 (const kg_args & a) { kg_launch_q6_K_st2<4, 2, 4>(a, 0); }
static void run_mc  (const kg_args & a) {
    const dim3 g(((a.nrows + 3)/4 + 3)/4, 1);
    switch (g_nc) {
        case 2: kepler_gemv_q6_K_mc<4, 4, 2, 2><<<g, 128>>>(a); break;
        case 3: kepler_gemv_q6_K_mc<4, 4, 2, 3><<<g, 128>>>(a); break;
        default: kepler_gemv_q6_K_mc<4, 4, 2, 4><<<g, 128>>>(a); break;
    }
}
static int g_nsm = 15;
template <int NC, int RPW, int RB, int MINB> static void run_kq(const kg_args & a) { kg_launch_q6_K_kq<NC, RPW, RB, MINB>(a, g_nsm, 0); }

int main(int argc, char ** argv) {
    const int nrows = 124160, K = 2048, nb = K/QK_K;
    const size_t rs = (size_t) nb*210, wbytes = rs*nrows;
    std::mt19937 rng(3);
    std::vector<uint8_t> hw(wbytes);
    for (auto & b : hw) b = rng() & 0xff;
    for (int r = 0; r < nrows; ++r) for (int b = 0; b < nb; ++b) {
        __half h = __float2half(0.0005f + 0.001f*(rng() % 1000)/1000.f);
        memcpy(&hw[r*rs + b*210 + 208], &h, 2);
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx(4*K);
    for (auto & v : hx) v = nd(rng);
    char * W; float * x, * y, * y2; uint32_t * dummy;
    CUDA_CHECK(cudaMalloc(&W, wbytes)); CUDA_CHECK(cudaMalloc(&x, 4*K*4)); CUDA_CHECK(cudaMalloc(&y, 4*(size_t)nrows*4));
    CUDA_CHECK(cudaMalloc(&y2, 4*(size_t)nrows*4)); CUDA_CHECK(cudaMalloc(&dummy, 4));
    CUDA_CHECK(cudaMemcpy(W, hw.data(), wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(x, hx.data(), 4*K*4, cudaMemcpyHostToDevice));
    kg_args a; memset(&a, 0, sizeof(a));
    a.W = W; a.x = x; a.y = y; a.row_stride = rs; a.nrows = nrows; a.nb = nb; a.n_used = 1; a.ne11 = 1;
    a.s_x_tok = K; a.s_y_tok = nrows;
    {
        cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        rd_only<<<15*8, 256>>>((const uint4 *) W, wbytes/16, dummy);
        CUDA_CHECK(cudaEventRecord(e0));
        for (int i = 0; i < 20; ++i) rd_only<<<15*8, 256>>>((const uint4 *) W, wbytes/16, dummy);
        CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
        float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        printf("read-only %.0f us (%.0f GB/s, %.1f MB)\n", ms*1000/20, wbytes/(ms/20*1e-3)/1e9, wbytes/1e6);
    }
    std::vector<float> ref(4*(size_t)nrows), got(4*(size_t)nrows);
    auto diff = [&](int nc) {
        CUDA_CHECK(cudaMemcpy(got.data(), y2, (size_t)nc*nrows*4, cudaMemcpyDeviceToHost));
        double md = 0, mx = 0;
        for (size_t i = 0; i < (size_t)nc*nrows; ++i) { md = fmax(md, fabs(got[i] - ref[i])); mx = fmax(mx, fabs(ref[i])); }
        return md/mx;
    };
    // reference per column: st (NC=1) on each column
    for (int t = 0; t < 4; ++t) { kg_args b = a; b.x = x + t*K; b.y = y + (size_t)t*nrows; run_st(b); }
    CUDA_CHECK(cudaMemcpy(ref.data(), y, 4*(size_t)nrows*4, cudaMemcpyDeviceToHost));
    printf("st   NC=1: %7.1f us\n", timeit(run_st, a));
    { kg_args b = a; b.y = y2; run_st2(b); }
    printf("st2  NC=2: %7.1f us  rel diff %.2e\n", timeit(run_st2, a), diff(2));
    for (int nc = 2; nc <= 4; ++nc) {
        g_nc = nc; kg_args b = a; b.y = y2; b.ne11 = 1; run_mc(b);
        printf("mc   NC=%d: %7.1f us  rel diff %.2e\n", nc, timeit(run_mc, a), diff(nc));
    }
    CUDA_CHECK(cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, 0));
#define KQ(NC, RPW, RB, MINB) { kg_args b = a; b.y = y2; run_kq<NC, RPW, RB, MINB>(b); \
        printf("kq<%d,%d,%d,%d> NC=%d: %7.1f us  rel diff %.2e\n", NC, RPW, RB, MINB, NC, timeit(run_kq<NC, RPW, RB, MINB>, a), diff(NC)); }
    KQ(1, 8, 1, 6) KQ(1, 8, 2, 6) KQ(1, 8, 4, 6) KQ(1, 8, 4, 8) KQ(1, 16, 4, 6)
    KQ(2, 4, 1, 6) KQ(2, 4, 2, 6) KQ(2, 4, 4, 6) KQ(2, 8, 2, 6) KQ(2, 8, 4, 4) KQ(2, 4, 2, 8)
    KQ(3, 4, 2, 4) KQ(3, 4, 4, 4) KQ(3, 4, 2, 5) KQ(3, 2, 2, 6)
    KQ(4, 4, 2, 4) KQ(4, 2, 2, 5)
    return 0;
}
