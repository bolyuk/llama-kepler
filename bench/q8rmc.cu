// Focused tuning of kepler_gemv_q8r_t2 (I2F exact, zero-spill configs) for NC = 1..4 across Qwen4 shapes.
// build: nvcc -O3 -std=c++17 -arch=sm_35 -o q8rmc2 q8rmc2.cu
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define QK8_0 32
#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while (0)

static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, 32);
    return x;
}

struct kg_args {
    const char  * W;
    const float * x;
    float       * y;
    int64_t row_stride;
    int64_t s_x_tok;
    int64_t s_y_tok;
    int nrows, nb;
};

static __device__ __forceinline__ float kg_q8r_dot(const uint4 q0, const uint4 q1, const float4 * xp) {
    const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 xv = __ldg(xp + i);
        s = fmaf((float) (int8_t) (w[i]      ), xv.x, s);
        s = fmaf((float) (int8_t) (w[i] >>  8), xv.y, s);
        s = fmaf((float) (int8_t) (w[i] >> 16), xv.z, s);
        s = fmaf((float) (int8_t) (w[i] >> 24), xv.w, s);
    }
    return s;
}

static __device__ __forceinline__ float kg_q8r_dot_reg(const uint4 q0, const uint4 q1, const float4 (&xv)[8]) {
    const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s = fmaf((float) (int8_t) (w[i]      ), xv[i].x, s);
        s = fmaf((float) (int8_t) (w[i] >>  8), xv[i].y, s);
        s = fmaf((float) (int8_t) (w[i] >> 16), xv[i].z, s);
        s = fmaf((float) (int8_t) (w[i] >> 24), xv[i].w, s);
    }
    return s;
}

template <int NW, int RB, int MINB, int NC>
static __global__ void __launch_bounds__(NW*32, MINB) kepler_gemv_q8r_base(const kg_args a) {
    __shared__ float red[NW][RB][NC];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int nb = a.nb, nrows = a.nrows, row0 = blockIdx.x*RB;
    const char * rp[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) rp[r] = a.W + (int64_t) min(row0 + r, nrows - 1)*a.row_stride;
    float acc[RB][NC];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;

    for (int b = 32*warp + lane; b < nb; b += 32*NW) {
        uint4 q[RB][2]; float d[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            d[r] = __half2float(__ldg((const half *) rp[r] + b));
            const uint4 * qp = (const uint4 *) (rp[r] + 2*nb + 32*b);
            q[r][0] = __ldg(qp);
            q[r][1] = __ldg(qp + 1);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 * xp = (const float4 *) (a.x + c*a.s_x_tok + 32*b);
            if constexpr (NC == 2) {
                (void) xp;
            } else if constexpr (NC == 1) {
#pragma unroll
                for (int r = 0; r < RB; ++r) acc[r][c] = fmaf(d[r], kg_q8r_dot(q[r][0], q[r][1], xp), acc[r][c]);
            } else {
                float4 xv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) xv[i] = __ldg(xp + i);
#pragma unroll
                for (int r = 0; r < RB; ++r) acc[r][c] = fmaf(d[r], kg_q8r_dot_reg(q[r][0], q[r][1], xv), acc[r][c]);
            }
        }
        if constexpr (NC == 2) {
            float4 xv[2][8];
#pragma unroll
            for (int c = 0; c < 2; ++c)
#pragma unroll
                for (int i = 0; i < 8; ++i) xv[c][i] = __ldg((const float4 *) (a.x + c*a.s_x_tok + 32*b) + i);
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const uint32_t w[8] = {q[r][0].x, q[r][0].y, q[r][0].z, q[r][0].w, q[r][1].x, q[r][1].y, q[r][1].z, q[r][1].w};
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float f0 = (float) (int8_t) (w[i]), f1 = (float) (int8_t) (w[i] >> 8);
                    const float f2 = (float) (int8_t) (w[i] >> 16), f3 = (float) (int8_t) (w[i] >> 24);
                    s0 = fmaf(f0, xv[0][i].x, s0); s0 = fmaf(f1, xv[0][i].y, s0); s0 = fmaf(f2, xv[0][i].z, s0); s0 = fmaf(f3, xv[0][i].w, s0);
                    s1 = fmaf(f0, xv[1][i].x, s1); s1 = fmaf(f1, xv[1][i].y, s1); s1 = fmaf(f2, xv[1][i].z, s1); s1 = fmaf(f3, xv[1][i].w, s1);
                }
                acc[r][0] = fmaf(d[r], s0, acc[r][0]);
                acc[r][1] = fmaf(d[r], s1, acc[r][1]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = warp_reduce_sum(acc[r][c]);
            if (lane == 0) red[warp][r][c] = v;
        }
    __syncthreads();
    if (threadIdx.x < RB*NC) {
        const int r = threadIdx.x % RB, c = threadIdx.x / RB;
        if (row0 + r < nrows) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) v += red[w][r][c];
            a.y[c*a.s_y_tok + row0 + r] = v;
        }
    }
}

template <int V> struct p2 { static constexpr int v = V <= 1 ? 1 : V <= 2 ? 2 : V <= 4 ? 4 : V <= 8 ? 8 : V <= 16 ? 16 : 32; };

// T_PER_BLK = 2 (16 weights = LDG.128 per lane), exact I2F unpack shared across NC columns,
// optional software-pipelined prefetch of next RB rows (PF=true)
template <int NW, int RPW, int RB, int MINB, int NC, bool PF>
static __global__ void __launch_bounds__(NW*32, MINB) kepler_gemv_q8r_t2(const kg_args a) {
    constexpr int V = RPW*NC, VP = p2<V>::v;
    static_assert(RPW % RB == 0 && VP <= 32, "");
    __shared__ float red[2][NW][VP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int sub = tid & 1;
    const int b   = tid >> 1;
    const int nb  = a.nb, nrows = a.nrows;
    const int64_t rs = a.row_stride;
    const int64_t qoff = 2*nb + 32*b + 16*sub;

    float4 xv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 * xp = (const float4 *) (a.x + c*a.s_x_tok + 32*b + 16*sub);
#pragma unroll
        for (int i = 0; i < 4; ++i) xv[c][i] = __ldg(xp + i);
    }

    const int ngroups = (nrows + RPW - 1) / RPW;
    int buf = 0;

    uint4 pfq[RB];
    half  pfd[RB];
    auto load_rb = [&](const int row_base) {
#pragma unroll
        for (int j = 0; j < RB; ++j) {
            const char * rp = a.W + (int64_t) min(row_base + j, nrows - 1) * rs;
            pfd[j] = __ldg((const half *) rp + b);
            pfq[j] = __ldg((const uint4 *) (rp + qoff));
        }
    };
    if constexpr (PF) {
        if (blockIdx.x < ngroups) load_rb(blockIdx.x * RPW);
    }

    for (int g = blockIdx.x; g < ngroups; g += gridDim.x) {
        const int row0 = g * RPW;
        float acc[VP];
#pragma unroll
        for (int v = 0; v < VP; ++v) acc[v] = 0.0f;

#pragma unroll
        for (int r = 0; r < RPW; r += RB) {
            uint4 q[RB];
            float d[RB];
            if constexpr (PF) {
#pragma unroll
                for (int j = 0; j < RB; ++j) {
                    q[j] = pfq[j];
                    d[j] = __half2float(pfd[j]);
                }
                if (r + RB < RPW) {
                    load_rb(row0 + r + RB);
                } else if (g + gridDim.x < ngroups) {
                    load_rb((g + gridDim.x) * RPW);
                }
            } else {
#pragma unroll
                for (int j = 0; j < RB; ++j) {
                    const char * rp = a.W + (int64_t) min(row0 + r + j, nrows - 1) * rs;
                    d[j] = __half2float(__ldg((const half *) rp + b));
                    q[j] = __ldg((const uint4 *) (rp + qoff));
                }
            }
#pragma unroll
            for (int j = 0; j < RB; ++j) {
                const uint32_t ws[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
                float s[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float f0 = (float)(int8_t)(ws[i]);
                    const float f1 = (float)(int8_t)(ws[i] >>  8);
                    const float f2 = (float)(int8_t)(ws[i] >> 16);
                    const float f3 = (float)(int8_t)(ws[i] >> 24);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        s[c] = fmaf(f0, xv[c][i].x, s[c]);
                        s[c] = fmaf(f1, xv[c][i].y, s[c]);
                        s[c] = fmaf(f2, xv[c][i].z, s[c]);
                        s[c] = fmaf(f3, xv[c][i].w, s[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    acc[(r + j)*NC + c] = d[j] * s[c];
                }
            }
        }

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
        constexpr int SP = 32 / VP;
        if (lane % SP == 0) {
            red[buf][warp][lane / SP] = acc[0];
        }
        __syncthreads();
        if (tid < V) {
            const int rr = tid / NC, cc = tid % NC;
            if (row0 + rr < nrows) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) sum += red[buf][w][tid];
                a.y[cc*a.s_y_tok + row0 + rr] = sum;
            }
        }
        buf ^= 1;
    }
}

template <typename Fn>
static double time_graph(Fn launch, int nrep = 40) {
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreate(&st));
    for (int i = 0; i < 5; ++i) launch(st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    cudaGraph_t g; cudaGraphExec_t ge;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < nrep; ++i) launch(st);
    CUDA_CHECK(cudaStreamEndCapture(st, &g));
    CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaGraphLaunch(ge, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaEventRecord(e0, st));
    CUDA_CHECK(cudaGraphLaunch(ge, st));
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaGraphExecDestroy(ge)); CUDA_CHECK(cudaGraphDestroy(g));
    CUDA_CHECK(cudaStreamDestroy(st));
    return (double) ms * 1000.0 / nrep;
}

template <int NC>
static void bench_shape(const char * label, int nrows, int K, int nsm) {
    const int nb = K / 32;
    const int64_t rs = (int64_t) nb * 34;
    const size_t wbytes = (size_t) nrows * rs;
    std::vector<uint8_t> hW(wbytes);
    std::vector<float> hx(NC * K);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> di(-127, 127);
    std::uniform_real_distribution<float> df(-1.0f, 1.0f);
    for (int r = 0; r < nrows; ++r) {
        half * dp = (half *) (hW.data() + r * rs);
        int8_t * qp = (int8_t *) (hW.data() + r * rs + 2 * nb);
        for (int b = 0; b < nb; ++b) dp[b] = __float2half(0.01f * (1.0f + df(rng)));
        for (int k = 0; k < K; ++k) qp[k] = (int8_t) di(rng);
    }
    for (int i = 0; i < NC * K; ++i) hx[i] = df(rng);

    char * dW; float * dx, * dy;
    CUDA_CHECK(cudaMalloc(&dW, wbytes));
    CUDA_CHECK(cudaMalloc(&dx, NC * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, NC * nrows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dW, hW.data(), wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), NC * K * sizeof(float), cudaMemcpyHostToDevice));
    kg_args a { dW, dx, dy, rs, K, nrows, nrows, nb };

    std::vector<float> href(NC * nrows), hgot(NC * nrows);
    auto run_base = [&](cudaStream_t st) {
        if constexpr (NC == 1) {
            kepler_gemv_q8r_base<2, 2, 8, 1><<<(nrows + 1)/2, 64, 0, st>>>(a);
        } else if constexpr (NC == 2) {
            kepler_gemv_q8r_base<2, 2, 8, 2><<<(nrows + 1)/2, 64, 0, st>>>(a);
        } else {
            if (nrows >= 1024) kepler_gemv_q8r_base<2, 8, 4, NC><<<(nrows + 7)/8, 64, 0, st>>>(a);
            else               kepler_gemv_q8r_base<2, 4, 8, NC><<<(nrows + 3)/4, 64, 0, st>>>(a);
        }
    };
    double t_base = time_graph(run_base);
    CUDA_CHECK(cudaMemcpy(href.data(), dy, NC * nrows * sizeof(float), cudaMemcpyDeviceToHost));

    auto check = [&](const char * name, auto fn) {
        CUDA_CHECK(cudaMemset(dy, 0, NC * nrows * sizeof(float)));
        double us = time_graph(fn);
        CUDA_CHECK(cudaMemcpy(hgot.data(), dy, NC * nrows * sizeof(float), cudaMemcpyDeviceToHost));
        float mdiff = 0.0f;
        for (int i = 0; i < NC * nrows; ++i) mdiff = fmaxf(mdiff, fabsf(hgot[i] - href[i]));
        printf("  %-26s %7.1f us  (%5.1f GB/s, %5.2fx vs base)  maxdiff=%.2e\n",
               name, us, (wbytes / 1e9) / (us / 1e6), t_base / us, mdiff);
    };

    printf("\n=== %s [%d x %d] NC=%d  (base=%.1f us) ===\n", label, nrows, K, NC, t_base);
    if (K == 2048) {
        if constexpr (NC == 1) {
            check("t2<4,8,2,8>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,8,2,8,1,false><<<nsm*8, 128, 0, st>>>(a); });
            check("t2<4,16,2,8> noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,16,2,8,1,false><<<nsm*8, 128, 0, st>>>(a); });
            check("t2<4,8,2,8>  PF",   [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,8,2,8,1,true ><<<nsm*8, 128, 0, st>>>(a); });
        } else if constexpr (NC == 2) {
            check("t2<4,8,2,6>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,8,2,6,2,false><<<nsm*6, 128, 0, st>>>(a); });
            check("t2<4,8,2,6>  PF",   [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,8,2,6,2,true ><<<nsm*6, 128, 0, st>>>(a); });
            check("t2<4,16,2,6> noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,16,2,6,2,false><<<nsm*6, 128, 0, st>>>(a); });
            check("t2<4,8,2,8>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,8,2,8,2,false><<<nsm*8, 128, 0, st>>>(a); });
            check("t2<4,8,4,6>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,8,4,6,2,false><<<nsm*6, 128, 0, st>>>(a); });
        } else if constexpr (NC == 3) {
            check("t2<4,4,2,4>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,4,2,4,3,false><<<nsm*4, 128, 0, st>>>(a); });
            check("t2<4,8,2,4>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,8,2,4,3,false><<<nsm*4, 128, 0, st>>>(a); });
            check("t2<4,8,2,4>  PF",   [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,8,2,4,3,true ><<<nsm*4, 128, 0, st>>>(a); });
            check("t2<4,8,2,5>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,8,2,5,3,false><<<nsm*5, 128, 0, st>>>(a); });
            check("t2<4,8,4,4>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,8,4,4,3,false><<<nsm*4, 128, 0, st>>>(a); });
        } else {
            check("t2<4,4,2,4>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,4,2,4,4,false><<<nsm*4, 128, 0, st>>>(a); });
            check("t2<4,8,2,4>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,8,2,4,4,false><<<nsm*4, 128, 0, st>>>(a); });
            check("t2<4,8,2,4>  PF",   [&](cudaStream_t st){ kepler_gemv_q8r_t2<4,8,2,4,4,true ><<<nsm*4, 128, 0, st>>>(a); });
        }
    } else if (K == 4096) {
        if constexpr (NC == 1) {
            check("t2<8,8,2,4>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<8,8,2,4,1,false><<<nsm*4, 256, 0, st>>>(a); });
        } else if constexpr (NC == 2) {
            check("t2<8,4,2,3>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<8,4,2,3,2,false><<<nsm*3, 256, 0, st>>>(a); });
            check("t2<8,8,2,3>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<8,8,2,3,2,false><<<nsm*3, 256, 0, st>>>(a); });
            check("t2<8,8,2,3>  PF",   [&](cudaStream_t st){ kepler_gemv_q8r_t2<8,8,2,3,2,true ><<<nsm*3, 256, 0, st>>>(a); });
        } else if constexpr (NC == 3) {
            check("t2<8,4,2,3>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<8,4,2,3,3,false><<<nsm*3, 256, 0, st>>>(a); });
            check("t2<8,8,2,2>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<8,8,2,2,3,false><<<nsm*2, 256, 0, st>>>(a); });
            check("t2<8,8,2,2>  PF",   [&](cudaStream_t st){ kepler_gemv_q8r_t2<8,8,2,2,3,true ><<<nsm*2, 256, 0, st>>>(a); });
        } else {
            check("t2<8,4,2,2>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<8,4,2,2,4,false><<<nsm*2, 256, 0, st>>>(a); });
            check("t2<8,8,2,2>  noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<8,8,2,2,4,false><<<nsm*2, 256, 0, st>>>(a); });
        }
    } else if (K == 8192) {
        if constexpr (NC == 2) {
            check("t2<16,4,2,2> noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<16,4,2,2,2,false><<<nsm*2, 512, 0, st>>>(a); });
            check("t2<16,8,2,1> noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<16,8,2,1,2,false><<<nsm*1, 512, 0, st>>>(a); });
        } else if constexpr (NC == 3) {
            check("t2<16,2,2,1> noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<16,2,2,1,3,false><<<nsm*1, 512, 0, st>>>(a); });
            check("t2<16,4,2,1> noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<16,4,2,1,3,false><<<nsm*1, 512, 0, st>>>(a); });
            check("t2<16,4,2,1> PF",   [&](cudaStream_t st){ kepler_gemv_q8r_t2<16,4,2,1,3,true ><<<nsm*1, 512, 0, st>>>(a); });
        } else if constexpr (NC == 4) {
            check("t2<16,2,2,1> noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<16,2,2,1,4,false><<<nsm*1, 512, 0, st>>>(a); });
            check("t2<16,4,2,1> noPF", [&](cudaStream_t st){ kepler_gemv_q8r_t2<16,4,2,1,4,false><<<nsm*1, 512, 0, st>>>(a); });
        }
    }

    CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dy));
}

int main() {
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    printf("Device: %s (cc %d.%d, %d SMs)\n", p.name, p.major, p.minor, p.multiProcessorCount);
    const int nsm = p.multiProcessorCount;

    bench_shape<1>("attn_qkv_gate", 6144, 2048, nsm);
    bench_shape<2>("attn_qkv_gate", 6144, 2048, nsm);
    bench_shape<3>("attn_qkv_gate", 6144, 2048, nsm);
    bench_shape<4>("attn_qkv_gate", 6144, 2048, nsm);
    bench_shape<1>("wo_k4096", 2048, 4096, nsm);
    bench_shape<2>("wo_k4096", 2048, 4096, nsm);
    bench_shape<3>("wo_k4096", 2048, 4096, nsm);
    bench_shape<4>("wo_k4096", 2048, 4096, nsm);
    bench_shape<2>("hc_down_inject", 260, 8192, nsm);
    bench_shape<3>("hc_down_inject", 260, 8192, nsm);
    bench_shape<4>("hc_down_inject", 260, 8192, nsm);
    return 0;
}
