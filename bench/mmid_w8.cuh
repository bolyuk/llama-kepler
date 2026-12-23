#pragma once
#include "mmid_new.cuh"

// R rows x 8 columns per thread
template <int R>
static __device__ __forceinline__ void km_step8(const float As[KM_KC][KM_BM], const float Bs[KM_KC][KM_BN], const int row, const int col, float acc[4][8]) {
#pragma unroll
    for (int k = 0; k < KM_KC; ++k) {
        float av[8];
        if constexpr (R == 2) {
            const float2 a0 = *(const float2 *) &As[k][row];
            av[0] = a0.x; av[1] = a0.y;
        } else {
            const float4 a0 = *(const float4 *) &As[k][row];
            av[0] = a0.x; av[1] = a0.y; av[2] = a0.z; av[3] = a0.w;
        }
        const float4 b0 = *(const float4 *) &Bs[k][col], b1 = *(const float4 *) &Bs[k][col + 4];
        const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int i = 0; i < R; ++i) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                acc[i][c] = fmaf(av[i], bv[c], acc[i][c]);
            }
        }
    }
}

static __device__ __forceinline__ void km_step4(const float As[KM_KC][KM_BM], const float Bs[KM_KC][KM_BN], const int row, const int col, float acc[4][8]) {
#pragma unroll
    for (int k = 0; k < KM_KC; ++k) {
        const float2 a = *(const float2 *) &As[k][row];
        const float4 b = *(const float4 *) &Bs[k][col];
        acc[0][0] = fmaf(a.x, b.x, acc[0][0]); acc[0][1] = fmaf(a.x, b.y, acc[0][1]); acc[0][2] = fmaf(a.x, b.z, acc[0][2]); acc[0][3] = fmaf(a.x, b.w, acc[0][3]);
        acc[1][0] = fmaf(a.y, b.x, acc[1][0]); acc[1][1] = fmaf(a.y, b.y, acc[1][1]); acc[1][2] = fmaf(a.y, b.z, acc[1][2]); acc[1][3] = fmaf(a.y, b.w, acc[1][3]);
    }
}

template <ggml_type type>
static __global__ void __launch_bounds__(128, 2) mmid_w8(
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

    const int arow = t & (KM_BM - 1), ahalf = t >> 6;
    const char * wrow = W + ts.expert*s_expert + (int64_t) min(row0 + arow, nrows - 1)*row_stride;
    const int bcol = t & (KM_BN - 1), bhalf = t >> 6;
    const float * ycol = nullptr;
    if (bcol < ncols) {
        ycol = y + (int64_t) ids_src[ts.col_low + bcol]*s11 + 16*bhalf;
    }
    // > 32 columns: 4 rows x 8 columns per thread, warp = 32 rows x 32 columns; <= 32: 2 rows x 8 columns, warp = 16 rows x 32 columns
    const int mode = ncols > 32 ? 2 : ncols > 16 ? 1 : 0;
    const int R    = mode == 2 ? 4 : 2;
    const int row  = mode == 2 ? 4*(lane & 7) + 32*(warp >> 1) : 2*(lane & 7) + 16*warp;
    const int col0 = mode == 2 ? 32*(warp & 1) + 8*(lane >> 3) : mode == 1 ? 8*(lane >> 3) : 4*(lane >> 3);
    const int C    = mode == 0 ? 4 : 8;

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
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
        km_deq16b<type>(raw, kc, ahalf, w);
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

        if (mode == 2) {
            km_step8<4>(As, Bs, row, col0, acc);
        } else if (mode == 1) {
            km_step8<2>(As, Bs, row, col0, acc);
        } else {
            km_step4(As, Bs, row, col0, acc);
        }
    }

#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int col = col0 + c;
        if (c >= C || col >= ncols) {
            continue;
        }
        const int de    = ids_dst[ts.col_low + col];
        const int token = de / n_used, slot = de % n_used;
        if (token >= ntok) {
            continue;
        }
        float * out = dst + slot*s1 + token*s2 + row0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = row + i;
            if (i < R && row0 + r < nrows) {
                out[r] = acc[i][c];
            }
        }
    }
}
