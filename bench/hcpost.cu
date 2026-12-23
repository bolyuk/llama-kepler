// hc_post of a prompt batch: the generic kernel (three 64-bit divisions per element, software on Kepler) against one with the indices
// taken from the block and thread numbers, 4 floats at once, x read once for the 4 streams. usage: hcpost [device]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%d %s\n", __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
template <bool gated> static __global__ void old_k(const float * x, const float * r, const float * post, float * dst, int64_t n_embd, int64_t hc, int64_t n_tokens,
        int64_t sx0, int64_t sx1, int64_t sr0, int64_t sr1, int64_t sr2, int64_t sp0, int64_t sp1, int64_t sd0, int64_t sd1, int64_t sd2, float gi, float go) {
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= n_embd*hc*n_tokens) return;
    const int64_t i0 = ir % n_embd, s = (ir / n_embd) % hc, it = ir / (n_embd*hc);
    float p = post[s*sp0 + it*sp1];
    if (gated) p = go * (1.0f / (1.0f + expf(-(gi * p))));
    float sum = x[i0*sx0 + it*sx1] * p; sum += r[i0*sr0 + s*sr1 + it*sr2];
    dst[i0*sd0 + s*sd1 + it*sd2] = sum;
}
template <int BS, bool gated> static __global__ void __launch_bounds__(BS) new_k(const float * x, const float * r, const float * post, float * dst,
        const int64_t sx1, const int64_t sr1, const int64_t sr2, const int64_t sp0, const int64_t sp1, const int64_t sd1, const int64_t sd2, const float gi, const float go) {
    const int t = blockIdx.y, i4 = blockIdx.x*BS + threadIdx.x;
    float p[4]; float4 v[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) { p[s] = post[s*sp0 + t*sp1]; if (gated) p[s] = go * (1.0f / (1.0f + expf(-(gi * p[s])))); }
    const float4 a = ((const float4 *) (x + t*sx1))[i4];
#pragma unroll
    for (int s = 0; s < 4; ++s) v[s] = ((const float4 *) (r + s*sr1 + t*sr2))[i4];
#pragma unroll
    for (int s = 0; s < 4; ++s) ((float4 *) (dst + s*sd1 + t*sd2))[i4] = make_float4(fmaf(a.x, p[s], v[s].x), fmaf(a.y, p[s], v[s].y), fmaf(a.z, p[s], v[s].z), fmaf(a.w, p[s], v[s].w));
}
template <typename F> static double tm(F f) { std::vector<float> t; for (int i = 0; i < 9; ++i) { cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a); f(); cudaEventRecord(b); CK(cudaEventSynchronize(b)); float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms); } std::sort(t.begin(), t.end()); return t[4]; }
int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0; CK(cudaSetDevice(dev)); cudaDeviceProp pr; cudaGetDeviceProperties(&pr, dev); printf("%s\n", pr.name);
    const int N = 2048, H = 4; std::mt19937 g(1); std::normal_distribution<float> nd;
    for (int T : {16, 128, 512, 1024}) {
        std::vector<float> hx((size_t) N*T), hr((size_t) N*H*T), hp((size_t) H*T), a(hr.size()), b(hr.size());
        for (auto & v : hx) v = nd(g); for (auto & v : hr) v = nd(g); for (auto & v : hp) v = nd(g);
        float *x, *r, *p, *d; CK(cudaMalloc(&x, hx.size()*4)); CK(cudaMalloc(&r, hr.size()*4)); CK(cudaMalloc(&p, hp.size()*4)); CK(cudaMalloc(&d, hr.size()*4));
        cudaMemcpy(x, hx.data(), hx.size()*4, cudaMemcpyHostToDevice); cudaMemcpy(r, hr.data(), hr.size()*4, cudaMemcpyHostToDevice); cudaMemcpy(p, hp.data(), hp.size()*4, cudaMemcpyHostToDevice);
        auto old = [&] { old_k<true><<<(int) (((int64_t) N*H*T + 255)/256), 256>>>(x, r, p, d, N, H, T, 1, N, 1, N, N*H, 1, H, 1, N, N*H, 0.7f, 2.0f); };
        old(); CK(cudaDeviceSynchronize()); cudaMemcpy(a.data(), d, a.size()*4, cudaMemcpyDeviceToHost); printf("%4d tokens: generic %.3f ms", T, tm(old));
        auto t1 = [&](auto kf, int BS) { auto f = [&] { kf<<<dim3(N/4/BS, T), BS>>>(x, r, p, d, N, N, N*H, 1, H, N, N*H, 0.7f, 2.0f); }; cudaMemset(d, 0, a.size()*4); f(); CK(cudaDeviceSynchronize());
            cudaMemcpy(b.data(), d, b.size()*4, cudaMemcpyDeviceToHost); size_t bad = 0; for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i]; printf(" | %d threads %.3f ms, %zu differ", BS, tm(f), bad); };
        t1(new_k<64, true>, 64); t1(new_k<128, true>, 128); t1(new_k<256, true>, 256); t1(new_k<512, true>, 512); puts("");
        cudaFree(x); cudaFree(r); cudaFree(p); cudaFree(d);
    }
}
