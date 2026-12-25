#pragma once
#include "cur.cuh"
template <ggml_type type, int MODE>
static __global__ void __launch_bounds__(128, 2) mmid_abl(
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
    if (!(MODE & 8) && bcol < ncols) {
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
    if (MODE & 1) { raw.h = make_uint4(t, t+1, t+2, t+3); raw.q = raw.h; raw.qh = raw.h; } else km_load<type>(wrow, 0, ahalf, raw);
    float4 b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        b[i] = ycol ? __ldg((const float4 *) ycol + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int kc = 0; kc < nkc; ++kc) {
        float w[16];
        if (MODE & 2) { const float * fr = (const float *) &raw.q; for (int i = 0; i < 16; ++i) w[i] = fr[i & 3]; } else km_deq16<type>(raw, kc, ahalf, w);
        float4 bcur[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            bcur[i] = b[i];
        }
        if (kc + 1 < nkc) { // prefetch the next step
            if (MODE & 1) { raw.q.x += kc; raw.q.y ^= kc; raw.q.z += kc; raw.q.w ^= kc; } else km_load<type>(wrow, kc + 1, ahalf, raw);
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

        if (MODE & 4) {
            for (int i = 0; i < 8; ++i) for (int c = 0; c < 4; ++c) acc[i][c] += As[(i*4 + c) & 31][t & 63] + Bs[i][t & 63];
        } else if (R == 8) {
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

