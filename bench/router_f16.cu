// Microbench for PLAN items 10 & 6: F16 MoE router [2048 x 256] (+ 257th shexp gate row) + top-8 selection
// (rank-counting vs warp-argmax, skipping 248 expf via exact softmax-after-top8 identity) for NC = 1..4 on Kepler.
// build: /opt/llm/cuda-11.8/bin/nvcc -O3 -std=c++17 -arch=sm_35 -o router_f16 router_f16.cu
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr int K = 2048, E = 256, TOPK = 8;

template <typename F> float tgraph(cudaStream_t s, F launch) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 200; ++i) launch();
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
    return 1000.0f * best / 200.0f;
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ float h2f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// Baseline R0_f32: one block of 256 threads per row, NC columns (matching mul_mat_vec_f)
template <int NC>
__global__ void r0_f32(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y) {
    __shared__ float red[NC][8];
    const float * w = W + (size_t) blockIdx.x * K;
    float s[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int i = threadIdx.x; i < K/4; i += 256) {
        const float4 a = __ldg((const float4 *) w + i);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 b = __ldg((const float4 *) (x + c*K) + i);
            s[c] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, s[c]))));
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s[c] = wsum(s[c]);
        if ((threadIdx.x & 31) == 0) red[c][threadIdx.x >> 5] = s[c];
    }
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = threadIdx.x < 8 ? red[c][threadIdx.x] : 0.0f;
            v = wsum(v);
            if (threadIdx.x == 0) y[c*E + blockIdx.x] = v;
        }
    }
}

// Baseline T0_warp: 1 warp per token, softmax all 256 -> 8 rounds warp argmax -> renorm
__global__ void t0_warp_full(const float * __restrict__ logits, float * __restrict__ wout, int * __restrict__ ids, int NC) {
    const int c = blockIdx.x;
    if (c >= NC) return;
    const int lane = threadIdx.x & 31;
    const float * lg = logits + c * E;
    float * wo = wout + c * TOPK;
    int * id = ids + c * E;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = lg[lane + 32*i];
    float m = v[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, v[i]);
    m = wmax(m);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = expf(v[i] - m); sum += v[i]; }
    sum = wsum(sum);
    const float inv = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv;
    float wsel = 0.0f, wtot = 0.0f;
    for (int k = 0; k < TOPK; ++k) {
        float bv = v[0]; int be = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) if (v[i] > bv) { bv = v[i]; be = lane + 32*i; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o);
            const int oe   = __shfl_xor_sync(0xffffffff, be, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        if ((be & 31) == lane) v[be >> 5] = -INFINITY;
        if (lane == k) { wsel = bv; id[k] = be; }
        wtot += bv;
    }
    if (lane < TOPK) wo[lane] = wsel / wtot;
}

// Fast T_warp_late: 1 warp per token, top-8 directly on raw logits -> expf ONLY on the 8 winners (mathematically identical!)
__device__ __forceinline__ void topk8_warp_late(const float * __restrict__ lg, float * __restrict__ wo, int * __restrict__ id) {
    const int lane = threadIdx.x & 31;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = lg[lane + 32*i];
    float zsel = 0.0f, zmax = 0.0f;
    for (int k = 0; k < TOPK; ++k) {
        float bv = v[0]; int be = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) if (v[i] > bv) { bv = v[i]; be = lane + 32*i; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o);
            const int oe   = __shfl_xor_sync(0xffffffff, be, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        if (k == 0) zmax = bv;
        if ((be & 31) == lane) v[be >> 5] = -INFINITY;
        if (lane == k) { zsel = bv; id[k] = be; }
    }
    float e = (lane < TOPK) ? expf(zsel - zmax) : 0.0f;
    float esum = e;
    esum += __shfl_xor_sync(0xffffffff, esum, 4);
    esum += __shfl_xor_sync(0xffffffff, esum, 2);
    esum += __shfl_xor_sync(0xffffffff, esum, 1);
    if (lane < TOPK) wo[lane] = e / esum;
}

// Fast T_rank: 256 threads per token, 1 expert per thread, O(256) broadcast rank count + 8 expf (ZERO syncs inside loop!)
__device__ __forceinline__ void topk8_rank_block(const float * __restrict__ lg, float * __restrict__ wo, int * __restrict__ id) {
    __shared__ float sz[E];
    __shared__ float sval[TOPK];
    const int e = threadIdx.x;
    const float ze = lg[e];
    sz[e] = ze;
    __syncthreads();
    int rank = 0;
#pragma unroll 16
    for (int f = 0; f < E; ++f) {
        const float zf = sz[f];
        if (zf > ze || (zf == ze && f < e)) rank++;
    }
    if (rank < TOPK) {
        id[rank] = e;
        sval[rank] = ze;
    }
    __syncthreads();
    if (e < 32) {
        const float zmax = sval[0];
        const float ex = (e < TOPK) ? expf(sval[e] - zmax) : 0.0f;
        float esum = ex;
        esum += __shfl_xor_sync(0xffffffff, esum, 4);
        esum += __shfl_xor_sync(0xffffffff, esum, 2);
        esum += __shfl_xor_sync(0xffffffff, esum, 1);
        if (e < TOPK) wo[e] = ex / esum;
    }
}

__global__ void k_t_warp_late(const float * lg, float * wo, int * id, int NC) {
    if (blockIdx.x < NC) topk8_warp_late(lg + blockIdx.x * E, wo + blockIdx.x * TOPK, id + blockIdx.x * E);
}
__global__ void k_t_rank(const float * lg, float * wo, int * id, int NC) {
    if (blockIdx.x < NC) topk8_rank_block(lg + blockIdx.x * E, wo + blockIdx.x * TOPK, id + blockIdx.x * E);
}

// Helper: F16 row dot against NC columns using LDG.128 (8 halfs per load, unpacked ONCE across NC columns!)
template <int NC, int RW>
__device__ __forceinline__ void dot_f16_rows(const uint4 * __restrict__ W16, const float * __restrict__ x,
        const int row0, const int lane, float s[NC][RW]) {
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < RW; ++r) s[c][r] = 0.0f;

    // K = 2048 -> 256 uint4s per row -> 8 iters per lane (32 lanes * 8 = 256)
    for (int i = lane; i < K/8; i += 32) {
        float4 x0[NC], x1[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            x0[c] = __ldg((const float4 *) (x + c*K) + 2*i);
            x1[c] = __ldg((const float4 *) (x + c*K) + 2*i + 1);
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const uint4 q = __ldg(W16 + (size_t) (row0 + r) * (K/8) + i);
            const float w0 = h2f(q.x & 0xFFFFu), w1 = h2f(q.x >> 16);
            const float w2 = h2f(q.y & 0xFFFFu), w3 = h2f(q.y >> 16);
            const float w4 = h2f(q.z & 0xFFFFu), w5 = h2f(q.z >> 16);
            const float w6 = h2f(q.w & 0xFFFFu), w7 = h2f(q.w >> 16);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                s[c][r] = fmaf(w0, x0[c].x, fmaf(w1, x0[c].y, fmaf(w2, x0[c].z, fmaf(w3, x0[c].w, s[c][r]))));
                s[c][r] = fmaf(w4, x1[c].x, fmaf(w5, x1[c].y, fmaf(w6, x1[c].z, fmaf(w7, x1[c].w, s[c][r]))));
            }
        }
    }
}

// Standalone F16 GEMV (NW warps/block, RW rows/warp) + optional 257th shexp gate row in block 0 warp 0
template <int NC, int NW, int RW>
__global__ void __launch_bounds__(NW*32) r_f16(
        const uint4 * __restrict__ W16, const float * __restrict__ x, float * __restrict__ y,
        const float * __restrict__ w_shexp, float * __restrict__ g_shexp) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * RW;
    float s[NC][RW];
    dot_f16_rows<NC, RW>(W16, x, row0, lane, s);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const float v = wsum(s[c][r]);
            if (lane == 0) y[c*E + row0 + r] = v;
        }
    }
    // 257th row: shexp gate (F32 weight, 8 KB) computed in block 0, warp 0
    if (w_shexp && blockIdx.x == 0 && warp == 0) {
        float gs[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) gs[c] = 0.0f;
        for (int i = lane; i < K/4; i += 32) {
            const float4 w = __ldg((const float4 *) w_shexp + i);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = __ldg((const float4 *) (x + c*K) + i);
                gs[c] = fmaf(w.x, xv.x, fmaf(w.y, xv.y, fmaf(w.z, xv.z, fmaf(w.w, xv.w, gs[c]))));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum(gs[c]);
            if (lane == 0) g_shexp[c] = 1.0f / (1.0f + expf(-v));
        }
    }
}

// FUSED: F16 GEMV + 257th shexp gate + last-CTA top-8 (MODE 0 = warp_late, MODE 1 = rank_block)
template <int NC, int NW, int RW, int MODE>
__global__ void __launch_bounds__(MODE == 1 ? 256 : NW*32) f_f16_fused(
        const uint4 * __restrict__ W16, const float * __restrict__ x, float * __restrict__ y,
        const float * __restrict__ w_shexp, float * __restrict__ g_shexp,
        float * __restrict__ wo, int * __restrict__ id, unsigned * __restrict__ cnt) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < NW) {
        const int row0 = (blockIdx.x * NW + warp) * RW;
        float s[NC][RW];
        dot_f16_rows<NC, RW>(W16, x, row0, lane, s);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const float v = wsum(s[c][r]);
                if (lane == 0) y[c*E + row0 + r] = v;
            }
        }
    }
    if (w_shexp && blockIdx.x == 0 && warp == 0) {
        float gs[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) gs[c] = 0.0f;
        for (int i = lane; i < K/4; i += 32) {
            const float4 w = __ldg((const float4 *) w_shexp + i);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = __ldg((const float4 *) (x + c*K) + i);
                gs[c] = fmaf(w.x, xv.x, fmaf(w.y, xv.y, fmaf(w.z, xv.z, fmaf(w.w, xv.w, gs[c]))));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum(gs[c]);
            if (lane == 0) g_shexp[c] = 1.0f / (1.0f + expf(-v));
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = (atomicAdd(cnt, 1) == gridDim.x - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) *cnt = 0;
    if constexpr (MODE == 0) {
        // 1 warp per token (warps 0..NC-1 run in parallel!)
        if (warp < NC) {
            topk8_warp_late(y + warp * E, wo + warp * TOPK, id + warp * E);
        }
    } else {
        // 256 threads per token sequentially across NC tokens
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            topk8_rank_block(y + c * E, wo + c * TOPK, id + c * E);
            __syncthreads();
        }
    }
}

template <int NC>
void run_nc(cudaStream_t st, float * W32, uint4 * W16, float * x, float * y, float * ws, float * gs,
            float * wo, int * id, unsigned * cnt, const std::vector<float> & ref_wo, const std::vector<int> & ref_id) {
    auto check = [&](const char * tag, float us) {
        std::vector<float> hwo(NC*TOPK); std::vector<int> hid(NC*E);
        CK(cudaMemcpy(hwo.data(), wo, 4*NC*TOPK, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hid.data(), id, 4*NC*E, cudaMemcpyDeviceToHost));
        int ok = 1; float me = 0.0f;
        for (int c = 0; c < NC; ++c) {
            for (int k = 0; k < TOPK; ++k) {
                if (hid[c*E + k] != ref_id[c*TOPK + k]) ok = 0;
                me = fmaxf(me, fabsf(hwo[c*TOPK + k] - ref_wo[c*TOPK + k]));
            }
        }
        printf("  NC=%d %-26s %6.2f us  ids=%s max_w_err=%.1e\n", NC, tag, us, ok ? "OK" : "DIFF", me);
    };

    float t;
    t = tgraph(st, [&]{ r0_f32<NC><<<E, 256, 0, st>>>(W32, x, y); t0_warp_full<<<NC, 32, 0, st>>>(y, wo, id, NC); });
    check("R0_f32 + T0_warp (now)", t);

    t = tgraph(st, [&]{ r_f16<NC, 4, 2><<<E/8, 128, 0, st>>>(W16, x, y, ws, gs); k_t_warp_late<<<NC, 32, 0, st>>>(y, wo, id, NC); });
    check("R_f16(4,2) + T_warp_late", t);

    t = tgraph(st, [&]{ r_f16<NC, 4, 2><<<E/8, 128, 0, st>>>(W16, x, y, ws, gs); k_t_rank<<<NC, 256, 0, st>>>(y, wo, id, NC); });
    check("R_f16(4,2) + T_rank", t);

    t = tgraph(st, [&]{ r_f16<NC, 8, 1><<<E/8, 256, 0, st>>>(W16, x, y, ws, gs); k_t_warp_late<<<NC, 32, 0, st>>>(y, wo, id, NC); });
    check("R_f16(8,1) + T_warp_late", t);

    t = tgraph(st, [&]{ f_f16_fused<NC, 4, 2, 0><<<E/8, 128, 0, st>>>(W16, x, y, ws, gs, wo, id, cnt); });
    check("F_f16(4,2) fused warp", t);

    t = tgraph(st, [&]{ f_f16_fused<NC, 8, 1, 0><<<E/8, 256, 0, st>>>(W16, x, y, ws, gs, wo, id, cnt); });
    check("F_f16(8,1) fused warp", t);

    t = tgraph(st, [&]{ f_f16_fused<NC, 8, 2, 0><<<E/16, 256, 0, st>>>(W16, x, y, ws, gs, wo, id, cnt); });
    check("F_f16(8,2) fused warp", t);

    t = tgraph(st, [&]{ f_f16_fused<NC, 8, 1, 1><<<E/8, 256, 0, st>>>(W16, x, y, ws, gs, wo, id, cnt); });
    check("F_f16(8,1) fused rank", t);

    t = tgraph(st, [&]{ f_f16_fused<NC, 8, 2, 1><<<E/16, 256, 0, st>>>(W16, x, y, ws, gs, wo, id, cnt); });
    check("F_f16(8,2) fused rank", t);
}

static uint16_t host_f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (exp << 10) | ((mant + 0x1000u) >> 13));
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    printf("dev %d (%s, cc %d.%d) router [%d x %d] f32=2.10MB -> f16=1.05MB\n", dev, prop.name, prop.major, prop.minor, K, E);
    cudaStream_t st; CK(cudaStreamCreate(&st));
    std::vector<float> hW((size_t) E*K), hx(4*K), hws(K);
    std::vector<uint16_t> hW16((size_t) E*K);
    srand(42);
    for (size_t i = 0; i < hW.size(); ++i) {
        hW[i] = (rand()%2001 - 1000) / 40000.0f;
        hW16[i] = host_f32_to_f16(hW[i]);
    }
    for (auto & v : hx) v = (rand()%2001 - 1000) / 1000.0f;
    for (auto & v : hws) v = (rand()%2001 - 1000) / 40000.0f;

    std::vector<float> ref_wo(4*TOPK);
    std::vector<int> ref_id(4*TOPK);
    for (int c = 0; c < 4; ++c) {
        std::vector<std::pair<float, int>> sc(E);
        for (int r = 0; r < E; ++r) {
            double s = 0;
            for (int i = 0; i < K; ++i) s += (double) hW[(size_t) r*K + i] * hx[c*K + i];
            sc[r] = { (float) s, r };
        }
        std::sort(sc.begin(), sc.end(), [](auto & a, auto & b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        double zmax = sc[0].first, esum = 0;
        for (int k = 0; k < TOPK; ++k) esum += exp(sc[k].first - zmax);
        for (int k = 0; k < TOPK; ++k) {
            ref_id[c*TOPK + k] = sc[k].second;
            ref_wo[c*TOPK + k] = (float) (exp(sc[k].first - zmax) / esum);
        }
    }

    float * W32, * x, * y, * ws, * gs, * wo; uint4 * W16; int * id; unsigned * cnt;
    CK(cudaMalloc(&W32, 4*hW.size())); CK(cudaMalloc(&W16, 2*hW16.size()));
    CK(cudaMalloc(&x, 4*4*K)); CK(cudaMalloc(&y, 4*4*E));
    CK(cudaMalloc(&ws, 4*K)); CK(cudaMalloc(&gs, 4*4));
    CK(cudaMalloc(&wo, 4*4*TOPK)); CK(cudaMalloc(&id, 4*4*E));
    CK(cudaMalloc(&cnt, 4)); CK(cudaMemset(cnt, 0, 4));
    CK(cudaMemcpy(W32, hW.data(), 4*hW.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(W16, hW16.data(), 2*hW16.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x, hx.data(), 4*4*K, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ws, hws.data(), 4*K, cudaMemcpyHostToDevice));

    run_nc<1>(st, W32, W16, x, y, ws, gs, wo, id, cnt, ref_wo, ref_id);
    run_nc<2>(st, W32, W16, x, y, ws, gs, wo, id, cnt, ref_wo, ref_id);
    run_nc<3>(st, W32, W16, x, y, ws, gs, wo, id, cnt, ref_wo, ref_id);
    run_nc<4>(st, W32, W16, x, y, ws, gs, wo, id, cnt, ref_wo, ref_id);
    return 0;
}
