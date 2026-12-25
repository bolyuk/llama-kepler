#pragma once
#include "common.cuh"
#include "mmid.cuh"
#define KG_IQ4NL_T0 0xBFAD9881u // kvalues_iq4nl: -127 -104 -83 -65
#define KG_IQ4NL_T1 0xF6EADDCFu //                -49  -35 -22 -10
#define KG_IQ4NL_T2 0x26190D01u //                  1   13  25  38
#define KG_IQ4NL_T3 0x71594535u //                 53   69  89 113
#define KG_IQ4NL_B0 0x3F2D1801u
#define KG_IQ4NL_B1 0x766A5D4Fu
#define KG_IQ4NL_B2 0xA6998D81u
#define KG_IQ4NL_B3 0xF1D9C5B5u

// 8 nibbles of q -> lo: the codebook bytes of the 4 low nibbles, hi: of the 4 high nibbles (byte order kept)
// BIASED: codebook + 128 (unsigned), for the PRMT byte -> float conversion
template <bool BIASED = false>
static __device__ __forceinline__ void kg_iq4nl_lookup(const uint32_t q, uint32_t & lo, uint32_t & hi) {
    const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    uint32_t t[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t l = __byte_perm(BIASED ? KG_IQ4NL_B0 : KG_IQ4NL_T0, BIASED ? KG_IQ4NL_B1 : KG_IQ4NL_T1, q >> (16*i));
        const uint32_t h = __byte_perm(BIASED ? KG_IQ4NL_B2 : KG_IQ4NL_T2, BIASED ? KG_IQ4NL_B3 : KG_IQ4NL_T3, q >> (16*i));
        t[i] = __byte_perm(l, h, sel >> (16*i));
    }
    lo = __byte_perm(t[0], t[1], 0x6420);
    hi = __byte_perm(t[0], t[1], 0x7531);
}

#define KM_BM 64
#define KM_BN 64
#define KM_KC 32 // 16 KB of shared memory per block: 3 blocks per SM on cc 3.5 (48 KB); 8 KB and 4 blocks: no faster

// Half (16 weights) of the 32-weight sub-block kc of one quantized row; raw bytes loaded one K step ahead.
struct km_raw {
    uint4 h, q, qh;
};

template <ggml_type type>
static __device__ __forceinline__ void km_load(const char * __restrict__ row, const int kc, const int half, km_raw & r) {
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        constexpr bool Q5 = type == GGML_TYPE_Q5_K;
        const int j = kc & 7;
        const char * blk = row + (int64_t) (kc >> 3) * (Q5 ? sizeof(block_q5_K) : sizeof(block_q4_K));
        r.h = __ldg((const uint4 *) blk);
        r.q = __ldg((const uint4 *) (blk + (Q5 ? 48 : 16) + 32*(j >> 1) + 16*half)); // qs bytes l = 16*half ..
        if (Q5) {
            r.qh = __ldg((const uint4 *) (blk + 16 + 16*half));
        }
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        const int j = kc & 7;
        const char * blk = row + (int64_t) (kc >> 3) * 136;
        const uint2 hd = __ldg((const uint2 *) blk);
        const uint2 qa = __ldg((const uint2 *) (blk + 8 + 16*j)), qb = __ldg((const uint2 *) (blk + 16 + 16*j));
        r.h = make_uint4(hd.x, hd.y, 0, 0);
        r.q = make_uint4(qa.x, qa.y, qb.x, qb.y); // all 16 bytes: low nibbles = weights 0..15, high = 16..31
    }
}

template <ggml_type type>
static __device__ __forceinline__ void km_deq16(const km_raw & r, const int kc, const int half, float * w) {
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        constexpr bool Q5 = type == GGML_TYPE_Q5_K;
        const int j = kc & 7, sh = 8*(j & 3);
        // scales: bytes 4..15 of the header; no indexed array, it would live in local memory
        const uint32_t s0 = r.h.y >> sh, s1 = r.h.z >> sh, s2 = r.h.w >> sh;
        const uint32_t sc = j < 4 ? s0 & 63 : (s2 & 0xF) | (((s0 >> 6) & 3) << 4);
        const uint32_t m  = j < 4 ? s1 & 63 : ((s2 >> 4) & 0xF) | (((s1 >> 6) & 3) << 4);
        const float d    = __half2float(__ushort_as_half((unsigned short) (r.h.x & 0xFFFF)));
        const float dmin = __half2float(__ushort_as_half((unsigned short) (r.h.x >> 16)));
        const float a = d * (float) sc, b = dmin * (float) m;
        const uint32_t qw[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
        const uint32_t hw[4] = {r.qh.x, r.qh.y, r.qh.z, r.qh.w};
        const int shift = 4*(j & 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ((qw[i] >> shift) & 0x0F0F0F0F) | (Q5 ? ((hw[i] >> j) & 0x01010101) << 4 : 0);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                w[4*i + k] = fmaf(a, (float) ((q >> (8*k)) & 0xFF), -b);
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        const int j = kc & 7;
        const int ls = ((r.h.y >> (4*j)) & 0xF) | (((r.h.x >> (16 + 2*j)) & 3) << 4);
        const float dl = __half2float(__ushort_as_half((unsigned short) (r.h.x & 0xFFFF))) * (float) (ls - 32);
        const uint32_t qq[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t lo, hi;
            kg_iq4nl_lookup(qq[i], lo, hi);
            const uint32_t v = half ? hi : lo;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                w[4*i + k] = dl * (float) (int8_t) (v >> (8*k));
            }
        }
    }
}

// R rows (row .. row+3, with R = 8 also row+32 .. row+35) x 4 columns per thread: the lanes of a warp read different banks
template <int R>
static __device__ __forceinline__ void km_step(const float As[KM_KC][KM_BM], const float Bs[KM_KC][KM_BN], const int row, const int col, float acc[8][4]) {
#pragma unroll
    for (int k = 0; k < KM_KC; ++k) {
        float av[8];
        if constexpr (R == 2) {
            const float2 a0 = *(const float2 *) &As[k][row];
            av[0] = a0.x; av[1] = a0.y;
        } else {
            const float4 a0 = *(const float4 *) &As[k][row];
            av[0] = a0.x; av[1] = a0.y; av[2] = a0.z; av[3] = a0.w;
            if constexpr (R == 8) {
                const float4 a1 = *(const float4 *) &As[k][row + 32];
                av[4] = a1.x; av[5] = a1.y; av[6] = a1.z; av[7] = a1.w;
            }
        }
        const float4 bb = *(const float4 *) &Bs[k][col];
        const float bv[4] = {bb.x, bb.y, bb.z, bb.w};
#pragma unroll
        for (int i = 0; i < R; ++i) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[i][c] = fmaf(av[i], bv[c], acc[i][c]);
            }
        }
    }
}

// block: 128 threads, 64 rows x up to 64 columns (one tile of one expert), 4 columns per thread. With more than 32 columns
// warp w owns columns 16w .. 16w+15 and 8 rows per thread. Most tiles are narrower (512 tokens: ~16 columns per expert):
// then the warps without columns take 1/2 or 3/4 of the rows, else one warp (and one scheduler of the SM) does all the work
template <ggml_type type>
static __global__ void __launch_bounds__(128, 2) kepler_mmid_gemm(
        const char * __restrict__ W, const float * __restrict__ y, float * __restrict__ dst,
        const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int K, const int nrows, const int64_t row_stride, const int64_t s_expert,
        const int64_t s11, const int64_t s1, const int64_t s2, const int n_used, const int ntok) {
    __shared__ float As[KM_KC][KM_BM];
    __shared__ float Bs[KM_KC][KM_BN];

    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.y];
    const int ncols = ts.col_high - ts.col_low;
    if (ncols <= 0 || ts.expert < 0) {
        return;
    }
    const int t    = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int row0 = blockIdx.x * KM_BM;

    // dequantization: thread t takes row t % 64, half t / 64 of each 32-weight sub-block
    const int arow = t & (KM_BM - 1), ahalf = t >> 6;
    const char * wrow = W + ts.expert*s_expert + (int64_t) min(row0 + arow, nrows - 1)*row_stride;
    // x gather: thread t takes column t % 64, 16 consecutive k (half t / 64 of the step)
    const int bcol = t & (KM_BN - 1), bhalf = t >> 6;
    const float * ycol = nullptr;
    if (bcol < ncols) {
        ycol = y + (int64_t) ids_src[ts.col_low + bcol]*s11 + 16*bhalf;
    }
    // R rows per thread, from row on; warp-uniform
    const int R    = ncols > 32 ? 8 : ncols > 16 ? 4 : 2;
    const int cw   = R == 8 ? warp : R == 4 ? warp & 1 : 0;
    const int row  = R == 8 ? 4*(lane & 7) : R == 4 ? 4*(lane & 7) + 32*(warp >> 1) : 2*(lane & 7) + 16*warp;
    const int col0 = 16*cw + 4*(lane >> 3);
    const bool active = 16*cw < ncols;

    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[i][c] = 0.0f;
        }
    }

    const int nkc = K / KM_KC;
    km_raw raw;
    km_load<type>(wrow, 0, ahalf, raw);
    float4 b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        b[i] = ycol ? __ldg((const float4 *) ycol + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int kc = 0; kc < nkc; ++kc) {
        float w[16];
        km_deq16<type>(raw, kc, ahalf, w);
        float4 bcur[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            bcur[i] = b[i];
        }
        if (kc + 1 < nkc) { // prefetch the next step
            km_load<type>(wrow, kc + 1, ahalf, raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                b[i] = ycol ? __ldg((const float4 *) (ycol + (kc + 1)*KM_KC) + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        __syncthreads(); // the previous step is done with As/Bs
#pragma unroll
        for (int l = 0; l < 16; ++l) {
            As[16*ahalf + l][arow] = w[l];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            Bs[16*bhalf + 4*i + 0][bcol] = bcur[i].x; Bs[16*bhalf + 4*i + 1][bcol] = bcur[i].y;
            Bs[16*bhalf + 4*i + 2][bcol] = bcur[i].z; Bs[16*bhalf + 4*i + 3][bcol] = bcur[i].w;
        }
        __syncthreads();

        if (R == 8) {
            if (active) {
                km_step<8>(As, Bs, row, col0, acc);
            }
        } else if (R == 4) {
            km_step<4>(As, Bs, row, col0, acc);
        } else {
            km_step<2>(As, Bs, row, col0, acc);
        }
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = col0 + c;
        if (col >= ncols) {
            continue;
        }
        const int de    = ids_dst[ts.col_low + col];
        const int token = de / n_used, slot = de % n_used;
        if (token >= ntok) {
            continue;
        }
        float * out = dst + slot*s1 + token*s2 + row0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = row + (i & 3) + (i >> 2)*32;
            if (i < R && row0 + r < nrows) {
                out[r] = acc[i][c];
            }
        }
    }
}

