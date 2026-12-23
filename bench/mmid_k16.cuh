#pragma once
#include "mmid_new.cuh"
template <int R>
static __device__ __forceinline__ void km_step16(const float As[16][KM_BM], const float Bs[16][KM_BN], const int row, const int col, float acc[8][4]) {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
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

template <ggml_type type>
static __global__ void __launch_bounds__(128, 2) mmid_k16(
        const char * __restrict__ W, const float * __restrict__ y, float * __restrict__ dst,
        const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int K, const int nrows, const int64_t row_stride, const int64_t s_expert,
        const int64_t s11, const int64_t s1, const int64_t s2, const int n_used, const int ntok) {
    __shared__ float As[16][KM_BM];
    __shared__ float Bs[16][KM_BN];

    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.y];
    const int ncols = ts.col_high - ts.col_low;
    if (ncols <= 0 || ts.expert < 0) {
        return;
    }
    const int t    = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int row0 = blockIdx.x * KM_BM;

    // steps of 16 k: threads 0..63 dequantize 16 weights of one row, threads 64..127 gather 16 values of one column
    const bool ta = t < 64;
    const char * wrow = W + ts.expert*s_expert + (int64_t) min(row0 + (t & 63), nrows - 1)*row_stride;
    const int bcol = t & 63;
    const float * ycol = nullptr;
    if (!ta && bcol < ncols) {
        ycol = y + (int64_t) ids_src[ts.col_low + bcol]*s11;
    }
    // columns 16 per warp; a narrow tile leaves warps without columns, they take half or 3/4 of the rows instead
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

    const int ns = K / 16;
    km_raw raw;
    float4 b[4];
    auto load = [&](const int s) {
        if (ta) {
            km_load<type>(wrow, s >> 1, s & 1, raw);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                b[i] = ycol ? __ldg((const float4 *) (ycol + 16*s) + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    };
    load(0);
    for (int s = 0; s < ns; ++s) {
        float w[16];
        if (ta) {
            km_deq16b<type>(raw, s >> 1, s & 1, w);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w[4*i] = b[i].x; w[4*i + 1] = b[i].y; w[4*i + 2] = b[i].z; w[4*i + 3] = b[i].w;
            }
        }
        if (s + 1 < ns) { // prefetch the next step
            load(s + 1);
        }

        __syncthreads(); // the previous step is done with As/Bs
        float * sm = (ta ? &As[0][0] : &Bs[0][0]) + bcol;
#pragma unroll
        for (int l = 0; l < 16; ++l) {
            sm[l*64] = w[l];
        }
        __syncthreads();

        if (R == 8) {
            if (active) {
                km_step16<8>(As, Bs, row, col0, acc);
            }
        } else if (R == 4) {
            km_step16<4>(As, Bs, row, col0, acc);
        } else {
            km_step16<2>(As, Bs, row, col0, acc);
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
