// Conditions of the decode graph for microbenchmarks: before every launch of the target the instruction caches are filled with other
// kernels (on every SMX) and L2 with other data. cold_time(f) = time of filler + f minus filler alone (the filler evicts itself).
#pragma once
#include "kepler-gemv.cu"
#include <vector>
#include <cstdio>
#include <cmath>
#include <chrono>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static __global__ void cold_l2(const float4 * p, float * o, const int n) { // reads n float4
    float s = 0.0f;
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) { const float4 v = __ldg(p + i); s += v.x + v.y + v.z + v.w; }
    if (s == 12345.678f) *o = s;
}
static char * cold_w; static float * cold_x, * cold_y; static int cold_sets = 1;
static void cold_init() {
    const size_t n = (size_t) 16 << 20; std::vector<uint16_t> h(n/2); for (auto & v : h) v = (uint16_t) (0x1000 + rand() % 0x2000);
    CK(cudaMalloc(&cold_w, n)); CK(cudaMemcpy(cold_w, h.data(), n, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&cold_x, 1 << 18)); CK(cudaMemset(cold_x, 0, 1 << 18)); CK(cudaMalloc(&cold_y, 1 << 18));
}
template <int R, int RB, int NC, bool PF> static void cold_k(const kg_args & a) { kepler_gemv_q8r_t2<16, R, RB, 1, NC, PF, false, true><<<15, 512>>>(a); }
static void cold_fill(int i) {
    kg_args a = {}; a.W = cold_w + (size_t) (i % 4 << 20); a.x = cold_x; a.y = cold_y; a.nb = 256; a.row_stride = 8704; a.nrows = 60; a.s_x_tok = 8192; a.s_y_tok = 260;
    a.fused_out = true; a.out_scale = 0.5f; a.y_silu = cold_y + 4096; a.n_silu = 256; a.s_silu_tok = 256;
    cold_k<4, 4, 2, true>(a); cold_k<4, 2, 3, true>(a); cold_k<4, 2, 4, false>(a); cold_k<8, 4, 2, true>(a); cold_k<8, 8, 2, false>(a); cold_k<8, 8, 3, false>(a);
    cold_k<8, 8, 4, false>(a); cold_k<4, 4, 3, true>(a); cold_k<4, 4, 4, false>(a); cold_k<8, 4, 3, true>(a); cold_k<8, 2, 4, false>(a); cold_k<8, 4, 4, false>(a);
    cold_l2<<<240, 256>>>((const float4 *) (cold_w + ((size_t) (i & 1) << 23)), cold_y, 1 << 18); // 4 MB
}
template <typename F> static double cold_tm(F f, int n = 200) {
    double best = 1e9;
    for (int r = 0; r < 5; ++r) {
        CK(cudaDeviceSynchronize()); auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) f(i);
        CK(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/n);
    }
    return best;
}
static double cold_t0 = 0;
template <typename F> static double cold_time(F f) {
    if (cold_t0 == 0) cold_t0 = cold_tm(cold_fill);
    return cold_tm([&](int i) { cold_fill(i); f(i); }) - cold_t0;
}
