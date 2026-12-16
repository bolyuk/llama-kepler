// MoE router (f32 [2048 x 256] GEMV) + top-8-of-256 selection (softmax, normalised weights), Qwen4 shape.
// Variants timed as a CUDA graph of 200 launches (us per launch incl. the ~2.2 us node gap on Kepler).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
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
    float best = 1e9;
    for (int r = 0; r < 5; ++r) { cudaEventRecord(a, s); cudaGraphLaunch(ge, s); cudaEventRecord(b, s); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); best = fminf(best, ms); }
    CK(cudaGetLastError());
    return 1000*best/200;
}

__device__ __forceinline__ float wsum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o); return v; }
__device__ __forceinline__ float wmax(float v) { for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o)); return v; }

// R0: one block of 256 threads per row (the shape of mul_mat_vec_f in the profile: grid 256, block 256)
__global__ void r_block(const float * W, const float * x, float * y) {
    __shared__ float red[8];
    const float * w = W + (size_t) blockIdx.x * K;
    float s = 0.f;
    for (int i = threadIdx.x; i < K/2; i += 256) {
        const float2 a = ((const float2 *) w)[i], b = __ldg((const float2 *) x + i);
        s = fmaf(a.x, b.x, s); s = fmaf(a.y, b.y, s);
    }
    s = wsum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) { s = threadIdx.x < 8 ? red[threadIdx.x] : 0.f; s = wsum(s); if (threadIdx.x == 0) y[blockIdx.x] = s; }
}

// R1: RW rows per warp, NW warps per block, float4 loads of W (ldg) and x
template <int NW, int RW>
__global__ void __launch_bounds__(NW*32) r_warp(const float * W, const float * x, float * y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x*NW + warp)*RW;
    float s[RW] = {};
#pragma unroll 4
    for (int i = lane; i < K/4; i += 32) {
        const float4 b = __ldg((const float4 *) x + i);
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const float4 a = __ldg((const float4 *) (W + (size_t) (row0 + r)*K) + i);
            s[r] = fmaf(a.x, b.x, s[r]); s[r] = fmaf(a.y, b.y, s[r]); s[r] = fmaf(a.z, b.z, s[r]); s[r] = fmaf(a.w, b.w, s[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) { const float v = wsum(s[r]); if (lane == 0) y[row0 + r] = v; }
}

// T0: one warp, 8 experts per lane: softmax, 8 rounds of warp argmax, normalise (the shape of topk_moe_cuda<256>)
__device__ __forceinline__ void topk_warp(const float * logits, float * wout, int * ids) {
    const int lane = threadIdx.x & 31;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = logits[lane + 32*i];
    float m = v[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, v[i]);
    m = wmax(m);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = __expf(v[i] - m); sum += v[i]; }
    sum = wsum(sum);
    const float inv = 1.f/sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv;
    float wsel = 0.f, wtot = 0.f;
    for (int k = 0; k < TOPK; ++k) {
        float bv = v[0]; int be = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) if (v[i] > bv) { bv = v[i]; be = lane + 32*i; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o); const int oe = __shfl_xor_sync(0xffffffff, be, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        if ((be & 31) == lane) v[be >> 5] = -INFINITY;
        if (lane == k) { wsel = bv; ids[k] = be; }
        wtot += bv;
    }
    if (lane < TOPK) wout[lane] = wsel / wtot;
}
__global__ void t_warp(const float * logits, float * wout, int * ids) { topk_warp(logits, wout, ids); }

// T1: 256 threads, one expert per thread; per round: warp argmax -> smem -> warp 0 -> broadcast
__device__ __forceinline__ void topk_block(const float * logits, float * wout, int * ids) {
    __shared__ float sv[8]; __shared__ int se[8]; __shared__ float sm[2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float v = logits[t];
    float m = wmax(v);
    if (lane == 0) sv[warp] = m;
    __syncthreads();
    if (warp == 0) { float q = lane < 8 ? sv[lane] : -INFINITY; q = wmax(q); if (lane == 0) sm[0] = q; }
    __syncthreads();
    v = __expf(v - sm[0]);
    float s = wsum(v);
    __syncthreads();
    if (lane == 0) sv[warp] = s;
    __syncthreads();
    if (warp == 0) { float q = lane < 8 ? sv[lane] : 0.f; q = wsum(q); if (lane == 0) sm[1] = q; }
    __syncthreads();
    v *= 1.f/sm[1];
    float wtot = 0.f, wk = 0.f;
    for (int k = 0; k < TOPK; ++k) {
        float bv = v; int be = t;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o); const int oe = __shfl_xor_sync(0xffffffff, be, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        if (lane == 0) { sv[warp] = bv; se[warp] = be; }
        __syncthreads();
        bv = sv[lane & 7]; be = se[lane & 7];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o); const int oe = __shfl_xor_sync(0xffffffff, be, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        __syncthreads();
        if (t == be) v = -INFINITY;
        if (t == k) { wk = bv; ids[k] = be; }
        wtot += bv;
    }
    if (t < TOPK) wout[t] = wk / wtot;
}
__global__ void t_block(const float * logits, float * wout, int * ids) { topk_block(logits, wout, ids); }

// F: router (warp per row) + top-k in the last block to finish (threadfence + counter)
template <int NW>
__global__ void __launch_bounds__(256) f_fused(const float * W, const float * x, float * y, float * wout, int * ids, unsigned * cnt) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x*NW + warp;
    if (warp < NW) {
        float s = 0.f;
#pragma unroll 4
        for (int i = lane; i < K/4; i += 32) {
            const float4 b = __ldg((const float4 *) x + i), a = __ldg((const float4 *) (W + (size_t) row*K) + i);
            s = fmaf(a.x, b.x, s); s = fmaf(a.y, b.y, s); s = fmaf(a.z, b.z, s); s = fmaf(a.w, b.w, s);
        }
        s = wsum(s);
        if (lane == 0) y[row] = s;
    }
    __threadfence();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) *cnt = 0; // reset for the next launch (graph replay)
    topk_block((const float *) y, wout, ids); // y is read through L2: written by other blocks, not via ldg
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0; CK(cudaSetDevice(dev));
    cudaStream_t st; cudaStreamCreate(&st);
    std::vector<float> hW((size_t) E*K), hx(K);
    srand(3);
    for (auto & v : hW) v = (rand()%2001 - 1000)/40000.f;
    for (auto & v : hx) v = (rand()%2001 - 1000)/1000.f;
    std::vector<double> ref(E);
    for (int r = 0; r < E; ++r) { double s = 0; for (int i = 0; i < K; ++i) s += (double) hW[(size_t) r*K + i]*hx[i]; ref[r] = s; }
    std::vector<int> order(E); for (int i = 0; i < E; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return ref[a] > ref[b]; });
    float * W, * x, * y, * wo; int * ids; unsigned * cnt;
    CK(cudaMalloc(&W, 4*hW.size())); CK(cudaMalloc(&x, 4*K)); CK(cudaMalloc(&y, 4*E)); CK(cudaMalloc(&wo, 4*TOPK));
    CK(cudaMalloc(&ids, 4*E)); CK(cudaMalloc(&cnt, 4)); CK(cudaMemset(cnt, 0, 4));
    CK(cudaMemcpy(W, hW.data(), 4*hW.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(x, hx.data(), 4*K, cudaMemcpyHostToDevice));
    auto chk_y = [&]() { std::vector<float> h(E); cudaMemcpy(h.data(), y, 4*E, cudaMemcpyDeviceToHost); double e = 0; for (int r = 0; r < E; ++r) e = fmax(e, fabs(h[r]-ref[r])); return e; };
    auto chk_t = [&]() { std::vector<int> h(TOPK); cudaMemcpy(h.data(), ids, 4*TOPK, cudaMemcpyDeviceToHost); int ok = 1; for (int k = 0; k < TOPK; ++k) ok &= h[k] == order[k]; return ok; };
    printf("dev %d router [%d x %d] f32 %.2f MB\n", dev, K, E, 4.0*E*K/1e6);
    float t;
    t = tgraph(st, [&]{ r_block<<<E, 256, 0, st>>>(W, x, y); });           printf("  R0 block/row       %6.2f us  err %.1e\n", t, chk_y());
    t = tgraph(st, [&]{ r_warp<4,1><<<E/4, 128, 0, st>>>(W, x, y); });      printf("  R1 NW4 RW1         %6.2f us  err %.1e\n", t, chk_y());
    t = tgraph(st, [&]{ r_warp<8,1><<<E/8, 256, 0, st>>>(W, x, y); });      printf("  R1 NW8 RW1         %6.2f us  err %.1e\n", t, chk_y());
    t = tgraph(st, [&]{ r_warp<2,1><<<E/2, 64, 0, st>>>(W, x, y); });       printf("  R1 NW2 RW1         %6.2f us  err %.1e\n", t, chk_y());
    t = tgraph(st, [&]{ r_warp<4,2><<<E/8, 128, 0, st>>>(W, x, y); });      printf("  R1 NW4 RW2         %6.2f us  err %.1e\n", t, chk_y());
    t = tgraph(st, [&]{ r_warp<2,2><<<E/4, 64, 0, st>>>(W, x, y); });       printf("  R1 NW2 RW2         %6.2f us  err %.1e\n", t, chk_y());
    t = tgraph(st, [&]{ r_warp<1,1><<<E, 32, 0, st>>>(W, x, y); });         printf("  R1 NW1 RW1         %6.2f us  err %.1e\n", t, chk_y());
    r_warp<4,1><<<E/4, 128, 0, st>>>(W, x, y); CK(cudaStreamSynchronize(st));
    t = tgraph(st, [&]{ t_warp<<<1, 32, 0, st>>>(y, wo, ids); });           printf("  T0 topk warp       %6.2f us  ids %s\n", t, chk_t() ? "ok" : "BAD");
    t = tgraph(st, [&]{ t_block<<<1, 256, 0, st>>>(y, wo, ids); });         printf("  T1 topk block      %6.2f us  ids %s\n", t, chk_t() ? "ok" : "BAD");
    t = tgraph(st, [&]{ r_block<<<E, 256, 0, st>>>(W, x, y); t_warp<<<1, 32, 0, st>>>(y, wo, ids); }); printf("  R0+T0 (now)        %6.2f us\n", t);
    t = tgraph(st, [&]{ f_fused<8><<<E/8, 256, 0, st>>>(W, x, y, wo, ids, cnt); }); printf("  F fused NW8        %6.2f us  ids %s err %.1e\n", t, chk_t() ? "ok" : "BAD", chk_y());
    t = tgraph(st, [&]{ f_fused<4><<<E/4, 256, 0, st>>>(W, x, y, wo, ids, cnt); }); printf("  F fused NW4(256t)  %6.2f us  ids %s err %.1e\n", t, chk_t() ? "ok" : "BAD", chk_y());
    return 0;
}
