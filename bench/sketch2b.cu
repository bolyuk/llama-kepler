// Microbench for PLAN item 21: 2-bit symmetric {-3, -1, +1, +3} bit-plane sketch for TARGET lm_head [124160 x 2048]
// (NC = 1, 2, 3 columns, reading the 63.6 MB 2-bit sketch ONCE across all NC columns, writing approximate 2-bit logits
// for non-candidates + exact q6_K rescore for top-480 candidates per card).
// build: /opt/llm/cuda-11.8/bin/nvcc -O3 -std=c++17 -arch=sm_35 -o sketch2b sketch2b.cu
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr int K = 2048;
constexpr int NROWS = 124160;
constexpr int NQ = K / 128; // 16 groups of 128 cols
constexpr int NT = 512;
constexpr int NBLK = 30;    // 2 blocks/SM on 15-SM K40 -> 30 * 16 = 480 candidates/card
constexpr int KGS_T = 16;

static __device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// 2-bit symmetric Lloyd-Max quantizer: q = 4*b_hi + 2*b_lo - 3 in {-3, -1, +1, +3}
// dot(q, x) = 2 * (2*dot(b_hi, x) + dot(b_lo, x)) - 3*sum(x)
// Full approximate logit = scale[r] * dot(q, x) + mu_dot_x
template <int NC, int B, int RPT>
__global__ void __launch_bounds__(NT, 2) kgs2_score_bp(
        const uint4 * __restrict__ bits_hi,
        const uint4 * __restrict__ bits_lo,
        const float * __restrict__ scale,
        const float * __restrict__ mu,
        const int nrows,
        const float * __restrict__ x,
        const int64_t sx,
        int * __restrict__ cand, // [NC][NBLK * KGS_T]
        float * __restrict__ y,  // [NC][nrows]
        const int64_t sy) {
    __shared__ uint32_t pl[NC][NQ][4][B];
    __shared__ float gdel[NC][NQ];
    __shared__ float sx_sh[NC];
    __shared__ float mdx_sh[NC];
    __shared__ float red[NT / 32];
    __shared__ float cs[NT];
    __shared__ int   ci[NT];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int QMAX = (1 << (B - 1)) - 1;

    // 1. Quantize each x column into B bit planes + compute sum(x) and dot(mu, x)
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float * xc = x + c * sx;
        for (int g = warp; g < NQ; g += NT / 32) {
            const float4 v = __ldg((const float4 *) (xc + 128 * g + 4 * lane));
            float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
            if (lane == 0) gdel[c][g] = mx > 0.f ? mx / (float) QMAX : 1.0f;
        }
        float s1 = 0.f, sm = 0.f;
        for (int k = tid; k < K; k += NT) {
            const float xv = __ldg(xc + k);
            s1 += xv;
            sm = fmaf(xv, __ldg(mu + k), sm);
        }
        s1 = wsum(s1);
        if (lane == 0) red[warp] = s1;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.f;
            for (int i = 0; i < NT / 32; ++i) tot += red[i];
            sx_sh[c] = tot;
        }
        sm = wsum(sm);
        __syncthreads();
        if (lane == 0) red[warp] = sm;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.f;
            for (int i = 0; i < NT / 32; ++i) tot += red[i];
            mdx_sh[c] = tot;
        }
        for (int w = warp; w < K / 32; w += NT / 32) {
            const int g = w >> 2;
            const int q = min(QMAX, max(-QMAX, __float2int_rn(__ldg(xc + 32 * w + lane) / gdel[c][g])));
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const uint32_t m = __ballot_sync(0xffffffffu, (q >> b) & 1);
                if (lane == 0) pl[c][g][w & 3][b] = m;
            }
        }
        __syncthreads();
    }

    // 2. Score all rows in this block's slice, reading bits_hi and bits_lo ONCE across NC columns
    const int r0 = (int) ((int64_t) nrows * blockIdx.x / gridDim.x);
    const int r1 = (int) ((int64_t) nrows * (blockIdx.x + 1) / gridDim.x);
    float b0[NC];
    int   i0[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { b0[c] = -INFINITY; i0[c] = -1; }

    for (int rb = r0 + tid; rb < r1; rb += RPT * NT) {
        float p[NC][RPT];
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int j = 0; j < RPT; ++j) p[c][j] = 0.f;

        for (int q = 0; q < NQ; ++q) {
            uint4 uhi[RPT], ulo[RPT];
#pragma unroll
            for (int j = 0; j < RPT; ++j) {
                const int r = min(rb + j * NT, r1 - 1);
                uhi[j] = __ldg(bits_hi + (int64_t) q * nrows + r);
                ulo[j] = __ldg(bits_lo + (int64_t) q * nrows + r);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float gd = gdel[c][q];
                uint32_t P[4][B];
#pragma unroll
                for (int h = 0; h < 4; ++h)
#pragma unroll
                    for (int b = 0; b < B; ++b) P[h][b] = pl[c][q][h][b];
#pragma unroll
                for (int j = 0; j < RPT; ++j) {
                    const uint32_t wh[4] = { uhi[j].x, uhi[j].y, uhi[j].z, uhi[j].w };
                    const uint32_t wl[4] = { ulo[j].x, ulo[j].y, ulo[j].z, ulo[j].w };
                    int ip = 0;
#pragma unroll
                    for (int b = 0; b < B; ++b) {
                        const int ch = __popc(wh[0] & P[0][b]) + __popc(wh[1] & P[1][b]) + __popc(wh[2] & P[2][b]) + __popc(wh[3] & P[3][b]);
                        const int cl = __popc(wl[0] & P[0][b]) + __popc(wl[1] & P[1][b]) + __popc(wl[2] & P[2][b]) + __popc(wl[3] & P[3][b]);
                        const int term = (2 * ch + cl) << b;
                        ip += (b == B - 1) ? -term : term;
                    }
                    p[c][j] = fmaf(gd, (float) ip, p[c][j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < RPT; ++j) {
            const int r = rb + j * NT;
            if (r < r1) {
                const float sr = __ldg(scale + r);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float sc = fmaf(sr, fmaf(2.0f, p[c][j], -3.0f * sx_sh[c]), mdx_sh[c]);
                    if (sc > b0[c]) { b0[c] = sc; i0[c] = r; }
                    y[c * sy + r] = sc; // finite 2-bit approximate logit!
                }
            }
        }
    }

    // 3. Per-column top-KGS_T selection from the NT per-thread winners (bitonic sort of 512 elems)
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        cs[tid] = b0[c];
        ci[tid] = i0[c];
        __syncthreads();
        for (int k = 2; k <= NT; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int l = tid ^ j;
                if (l > tid) {
                    const bool desc = (tid & k) == 0;
                    if ((cs[tid] < cs[l]) == desc) {
                        const float t = cs[tid]; cs[tid] = cs[l]; cs[l] = t;
                        const int   v = ci[tid]; ci[tid] = ci[l]; ci[l] = v;
                    }
                }
                __syncthreads();
            }
        }
        if (tid < KGS_T) {
            cand[c * (gridDim.x * KGS_T) + blockIdx.x * KGS_T + tid] = ci[tid];
        }
        __syncthreads();
    }
}

template <typename F> float tgraph(cudaStream_t s, F launch) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 40; ++i) launch();
    CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
    float best = 1e9f;
    for (int r = 0; r < 5; ++r) {
        cudaEventRecord(a, s); cudaGraphLaunch(ge, s); cudaEventRecord(b, s); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); best = fminf(best, ms);
    }
    CK(cudaGetLastError());
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaEventDestroy(a); cudaEventDestroy(b);
    return 1000.0f * best / 40.0f;
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    printf("dev %d (%s, cc %d.%d) 2-bit sketch [%d x %d] = %.1f MB\n", dev, prop.name, prop.major, prop.minor, NROWS, K, 2.0 * NROWS * K / 8 / 1e6);
    cudaStream_t st; CK(cudaStreamCreate(&st));
    uint4 * bhi, * blo; float * sc, * mu, * x, * y; int * cand;
    const size_t bsz = (size_t) NROWS * K / 8;
    CK(cudaMalloc(&bhi, bsz)); CK(cudaMalloc(&blo, bsz));
    CK(cudaMalloc(&sc, NROWS * 4)); CK(cudaMalloc(&mu, K * 4));
    CK(cudaMalloc(&x, 3 * K * 4)); CK(cudaMalloc(&y, 3 * NROWS * 4));
    CK(cudaMalloc(&cand, 3 * NBLK * KGS_T * 4));
    CK(cudaMemset(bhi, 0x55, bsz)); CK(cudaMemset(blo, 0x33, bsz));
    CK(cudaMemset(sc, 0, NROWS * 4)); CK(cudaMemset(mu, 0, K * 4)); CK(cudaMemset(x, 0, 3 * K * 4));

    printf("  NC=1 B=4 RPT=1: %6.1f us\n", tgraph(st, [&]{ kgs2_score_bp<1, 4, 1><<<NBLK, NT, 0, st>>>(bhi, blo, sc, mu, NROWS, x, K, cand, y, NROWS); }));
    printf("  NC=1 B=4 RPT=2: %6.1f us\n", tgraph(st, [&]{ kgs2_score_bp<1, 4, 2><<<NBLK, NT, 0, st>>>(bhi, blo, sc, mu, NROWS, x, K, cand, y, NROWS); }));
    printf("  NC=1 B=5 RPT=1: %6.1f us\n", tgraph(st, [&]{ kgs2_score_bp<1, 5, 1><<<NBLK, NT, 0, st>>>(bhi, blo, sc, mu, NROWS, x, K, cand, y, NROWS); }));
    printf("  NC=2 B=4 RPT=1: %6.1f us\n", tgraph(st, [&]{ kgs2_score_bp<2, 4, 1><<<NBLK, NT, 0, st>>>(bhi, blo, sc, mu, NROWS, x, K, cand, y, NROWS); }));
    printf("  NC=2 B=4 RPT=2: %6.1f us\n", tgraph(st, [&]{ kgs2_score_bp<2, 4, 2><<<NBLK, NT, 0, st>>>(bhi, blo, sc, mu, NROWS, x, K, cand, y, NROWS); }));
    printf("  NC=2 B=5 RPT=1: %6.1f us\n", tgraph(st, [&]{ kgs2_score_bp<2, 5, 1><<<NBLK, NT, 0, st>>>(bhi, blo, sc, mu, NROWS, x, K, cand, y, NROWS); }));
    printf("  NC=3 B=4 RPT=1: %6.1f us\n", tgraph(st, [&]{ kgs2_score_bp<3, 4, 1><<<NBLK, NT, 0, st>>>(bhi, blo, sc, mu, NROWS, x, K, cand, y, NROWS); }));
    printf("  NC=3 B=5 RPT=1: %6.1f us\n", tgraph(st, [&]{ kgs2_score_bp<3, 5, 1><<<NBLK, NT, 0, st>>>(bhi, blo, sc, mu, NROWS, x, K, cand, y, NROWS); }));
    return 0;
}
