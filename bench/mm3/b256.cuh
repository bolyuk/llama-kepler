#pragma once
#include "cur.cuh"
template <int R>
static __device__ __forceinline__ void km_stepw(const float As[KM_KC][128], const float Bs[KM_KC][KM_BN], const int row, const int col, float acc[8][4]) {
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

template <ggml_type type, int NARROW>
static __global__ void __launch_bounds__(256, 2) mmid_b256(
        const char * __restrict__ W, const float * __restrict__ y, float * __restrict__ dst,
        const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int K, const int nrows, const int64_t row_stride, const int64_t s_expert,
        const int64_t s11, const int64_t s1, const int64_t s2, const int n_used, const int ntok) {
    __shared__ float As[KM_KC][128];
    __shared__ float Bs[KM_KC][KM_BN];

    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.y];
    const int ncols = ts.col_high - ts.col_low;
    if (ncols <= 0 || ts.expert < 0) {
        return;
    }
    const int t    = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int row0 = blockIdx.x * 128;

    // dequantization: thread t takes row t % 64, half t / 64 of each 32-weight sub-block
    const int arow = t & 127, ahalf = t >> 7;
    const char * wrow = W + ts.expert*s_expert + (int64_t) min(row0 + arow, nrows - 1)*row_stride;
    if (NARROW && ncols <= NARROW) {
        // few columns: the thread keeps its 16 weights in registers and takes x from shared memory; no weights in shared memory
        constexpr int NC4 = NARROW/4;
        float4 a4[NC4 > 0 ? NC4 : 1];
#pragma unroll
        for (int i = 0; i < NC4; ++i) a4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int nk = K / KM_KC;
        km_raw rw;
        km_load<type>(wrow, 0, ahalf, rw);
        // x: column t % NARROW, 4 consecutive k (32/4 = 8 groups): NARROW*8 threads, two steps buffered
        const int xc = t % NARROW, xg = t / NARROW;
        const float * xp = xg < 8 && xc < ncols ? y + (int64_t) ids_src[ts.col_low + xc]*s11 + 4*xg : nullptr;
        float4 xn = xp ? __ldg((const float4 *) xp) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int kc = 0; kc < nk; ++kc) {
            float w[16];
            km_deq16<type>(rw, kc, ahalf, w);
            const float4 xv = xn;
            if (kc + 1 < nk) {
                km_load<type>(wrow, kc + 1, ahalf, rw);
                if (xp) xn = __ldg((const float4 *) (xp + (kc + 1)*KM_KC));
            }
            const int bo = (kc & 1)*32; // the other half may still be read
            if (xg < 8) {
                Bs[4*xg + 0][bo + xc] = xv.x; Bs[4*xg + 1][bo + xc] = xv.y;
                Bs[4*xg + 2][bo + xc] = xv.z; Bs[4*xg + 3][bo + xc] = xv.w;
            }
            __syncthreads();
#pragma unroll
            for (int l = 0; l < 16; ++l) {
#pragma unroll
                for (int i = 0; i < NC4; ++i) {
                    const float4 b4 = *(const float4 *) &Bs[16*ahalf + l][bo + 4*i];
                    a4[i].x = fmaf(w[l], b4.x, a4[i].x); a4[i].y = fmaf(w[l], b4.y, a4[i].y);
                    a4[i].z = fmaf(w[l], b4.z, a4[i].z); a4[i].w = fmaf(w[l], b4.w, a4[i].w);
                }
            }
        }
        __syncthreads();
        if (ahalf) {
#pragma unroll
            for (int i = 0; i < NC4; ++i) {
                As[4*i + 0][arow] = a4[i].x; As[4*i + 1][arow] = a4[i].y; As[4*i + 2][arow] = a4[i].z; As[4*i + 3][arow] = a4[i].w;
            }
        }
        __syncthreads();
        if (ahalf || row0 + arow >= nrows) return;
#pragma unroll
        for (int i = 0; i < NC4; ++i) {
            const float v[4] = {a4[i].x, a4[i].y, a4[i].z, a4[i].w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = 4*i + c;
                if (col < ncols) {
                    const int de = ids_dst[ts.col_low + col], token = de / n_used, slot = de % n_used;
                    if (token < ntok) dst[slot*s1 + token*s2 + row0 + arow] = v[c] + As[col][arow];
                }
            }
        }
        return;
    }
    // x gather: thread t takes column t % 64, 16 consecutive k (half t / 64 of the step)
    const int bcol = t & (KM_BN - 1), bhalf = (t >> 6) & 1; const bool bown = t < 128;
    const float * ycol = nullptr;
    if (bown && bcol < ncols) {
        ycol = y + (int64_t) ids_src[ts.col_low + bcol]*s11 + 16*bhalf;
    }
    // R rows per thread, from row on; warp-uniform
    const int R    = ncols > 32 ? 8 : ncols > 16 ? 4 : 2;
    const int cw   = R == 8 ? warp & 3 : R == 4 ? warp & 1 : 0;
    const int row  = R == 8 ? 4*(lane & 7) + 64*(warp >> 2) : R == 4 ? 4*(lane & 7) + 32*(warp >> 1) : 2*(lane & 7) + 16*warp;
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
        if (bown)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            Bs[16*bhalf + 4*i + 0][bcol] = bcur[i].x; Bs[16*bhalf + 4*i + 1][bcol] = bcur[i].y;
            Bs[16*bhalf + 4*i + 2][bcol] = bcur[i].z; Bs[16*bhalf + 4*i + 3][bcol] = bcur[i].w;
        }
        __syncthreads();

        if (R == 8) {
            if (active) {
                km_stepw<8>(As, Bs, row, col0, acc);
            }
        } else if (R == 4) {
            km_stepw<4>(As, Bs, row, col0, acc);
        } else {
            km_stepw<2>(As, Bs, row, col0, acc);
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

