// grouped expert GEMM of the prefill, taken apart: fixed cost per tile and which part of the loop it is
#include "k.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
typedef void (*kfn)(const char *, const float *, float *, const int32_t *, const int32_t *, const ggml_cuda_mm_id_tile_spec *,
    int, int, int64_t, int64_t, int64_t, int64_t, int64_t, int, int);
template <ggml_type T> void run(const char * n, int K, int N, int bs) {
    std::mt19937 rng(3); const int E = 256, ntok = 2048, U = 8; const size_t rs = (size_t) K/256*bs, es = rs*N;
    std::vector<uint8_t> w(es*E); for (size_t i = 0; i + 4 <= w.size(); i += 4) { uint32_t v = rng(); memcpy(&w[i], &v, 4); }
    for (size_t o = 0; o < w.size(); o += bs) { w[o] = 0; w[o + 1] = 0x14; if (T != GGML_TYPE_IQ4_XS) { w[o + 2] = 0; w[o + 3] = 0x18; } }
    const int nx = K == 2048 ? ntok : ntok*U; std::vector<float> x((size_t) nx*K); for (auto & v : x) v = (rng() % 2000)/1000.0f - 1;
    char * dw; float * dx, * dd; int32_t * dis, * did; ggml_cuda_mm_id_tile_spec * dts;
    CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dx, x.size()*4)); CK(cudaMalloc(&dd, (size_t) ntok*U*N*4)); CK(cudaMalloc(&dis, ntok*U*4)); CK(cudaMalloc(&did, ntok*U*4)); CK(cudaMalloc(&dts, 4*E*16));
    CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, x.data(), x.size()*4, cudaMemcpyHostToDevice));
    kfn f[] = {od::kepler_mmid_gemm<T>, nw::kepler_mmid_gemm<T>};
    const char * nm[] = {"0124", "3 columns"}; const int nv = 2;
    std::vector<float> o0((size_t) ntok*U*N), o1(o0.size());
    printf("%s, 1024 tokens, ms\n", n);
    for (double sg : {0.5, 1.0, 1.5}) {
        std::vector<double> pr(E); std::normal_distribution<double> nd; for (auto & p : pr) p = exp(sg*nd(rng));
        std::vector<std::vector<int>> cols(E); std::discrete_distribution<int> dd2(pr.begin(), pr.end());
        for (int t = 0; t < 1024; ++t) { bool used[256] = {}; for (int u = 0; u < U; ++u) { int e; do e = dd2(rng); while (used[e]); used[e] = true; cols[e].push_back(t*U + u); } }
        std::vector<int32_t> is, id; std::vector<ggml_cuda_mm_id_tile_spec> ts;
        for (int e = 0; e < E; ++e) for (size_t c = 0; c < cols[e].size(); c += 64) { const int m = std::min<int>(64, cols[e].size() - c), lo = id.size();
            for (int k = 0; k < m; ++k) { id.push_back(cols[e][c + k]); is.push_back(K == 2048 ? id.back()/U : id.back()); } ts.push_back({e, lo, lo + m, 0}); }
        printf("  sigma %.1f, %zu tiles\n", sg, ts.size());
        auto cls = [](const ggml_cuda_mm_id_tile_spec & t) { const int n = t.col_high - t.col_low; return n <= 16 ? (n - 1)/4 : n <= 24 ? 4 : n <= 32 ? 5 : n <= 48 ? 6 : 7; };
        for (int srt = 0; srt < 3; ++srt) {
            auto t2 = ts;
            if (srt == 1) std::stable_sort(t2.begin(), t2.end(), [&](auto & a, auto & b) { return cls(a) > cls(b); });
            if (srt == 2) std::stable_sort(t2.begin(), t2.end(), [&](auto & a, auto & b) { return cls(a) < cls(b); });
            CK(cudaMemcpy(dis, is.data(), is.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(did, id.data(), id.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dts, t2.data(), t2.size()*16, cudaMemcpyHostToDevice));
            for (int v = 0; v < nv; ++v) {
                cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float best = 1e9;
                for (int r = 0; r < 6; ++r) { cudaEventRecord(a);
                    f[v]<<<dim3((N + 127)/128, t2.size()), 256>>>(dw, dx, dd, dis, did, dts, K, N, rs, es, K, N, (int64_t) N*U, U, ntok);
                    CK(cudaGetLastError()); cudaEventRecord(b); CK(cudaEventSynchronize(b)); float ms; cudaEventElapsedTime(&ms, a, b); best = std::min(best, ms); }
                printf("    %-22s %-12s %8.3f\n", srt == 0 ? "tiles by expert" : srt == 1 ? "wide tiles first" : "narrow tiles first", nm[v], best); fflush(stdout); }
        }
    }
    cudaFree(dw); cudaFree(dx); cudaFree(dd); cudaFree(dis); cudaFree(did); cudaFree(dts);
}
int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); printf("== %s\n", p.name);
    run<GGML_TYPE_IQ4_XS>("gate/up iq4_xs 2048x256", 2048, 256, 136);
    run<GGML_TYPE_Q4_K>("gate/up q4_K 2048x256", 2048, 256, 144);
    run<GGML_TYPE_Q4_K>("down q4_K 256x2048", 256, 2048, 144);
    run<GGML_TYPE_Q5_K>("down q5_K 256x2048", 256, 2048, 176);
}
