// grouped expert GEMM of the prefill: production against variants, expert use as skewed as in a real batch
#include "mmid_prod.cuh"
#include "mmid_new.cuh"
#include "mmid_k16.cuh"
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
typedef void (*kfn)(const char *, const float *, float *, const int32_t *, const int32_t *, const ggml_cuda_mm_id_tile_spec *,
    int, int, int64_t, int64_t, int64_t, int64_t, int64_t, int, int);
int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); printf("%s\n", p.name);
    std::mt19937 rng(3); std::normal_distribution<float> nd(0, 1);
    struct S { const char * n; ggml_type t; int K, N, bs; } sh[] = {
        {"gate/up iq4_xs 2048x256", GGML_TYPE_IQ4_XS, 2048, 256, 136}, {"gate/up q4_K 2048x256", GGML_TYPE_Q4_K, 2048, 256, 144},
        {"down q4_K 256x2048", GGML_TYPE_Q4_K, 256, 2048, 144}, {"down q5_K 256x2048", GGML_TYPE_Q5_K, 256, 2048, 176}};
    for (auto & s : sh) for (int ntok : {512, 1024}) {
        const int E = 256, U = 8; const size_t rs = (size_t) s.K/256*s.bs, es = rs*s.N;
        std::vector<uint8_t> w(es*E); for (size_t i = 0; i + 4 <= w.size(); i += 4) { uint32_t v = rng(); memcpy(&w[i], &v, 4); }
        for (size_t o = 0; o < w.size(); o += s.bs) { w[o] = 0; w[o + 1] = 0x14; if (s.t != GGML_TYPE_IQ4_XS) { w[o + 2] = 0; w[o + 3] = 0x18; } }
        std::vector<float> pe(E); for (auto & x : pe) x = nd(rng);
        std::vector<std::vector<int>> cols(E);
        for (int t = 0; t < ntok; ++t) { // top 8 of a noisy preference
            std::vector<std::pair<float, int>> g(E); for (int e = 0; e < E; ++e) g[e] = {-(0.8f*pe[e] + 1.5f*nd(rng)), e};
            std::partial_sort(g.begin(), g.begin() + U, g.end()); for (int u = 0; u < U; ++u) cols[g[u].second].push_back(t*U + u);
        }
        std::vector<int32_t> is, id; std::vector<ggml_cuda_mm_id_tile_spec> ts; int h[4] = {};
        for (int e = 0; e < E; ++e) { const int lo = is.size(); for (int c : cols[e]) { is.push_back(s.K == 2048 ? c/U : c); id.push_back(c); }
            for (int a = lo; a < (int) is.size(); a += 64) { const int b = std::min(a + 64, (int) is.size()); ts.push_back({e, a, b, 0}); h[(b - a - 1)/16]++; } }
        const int nx = s.K == 2048 ? ntok : ntok*U; std::vector<float> x((size_t) nx*s.K); for (auto & v : x) v = nd(rng);
        char * dw; float * dx, * dd; int32_t * dis, * did; ggml_cuda_mm_id_tile_spec * dts; const size_t nd_ = (size_t) ntok*U*s.N;
        CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dx, x.size()*4)); CK(cudaMalloc(&dd, nd_*4)); CK(cudaMalloc(&dis, is.size()*4)); CK(cudaMalloc(&did, id.size()*4)); CK(cudaMalloc(&dts, ts.size()*16));
        CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, x.data(), x.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dis, is.data(), is.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(did, id.data(), id.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dts, ts.data(), ts.size()*16, cudaMemcpyHostToDevice));
        printf("%s, %d tokens: %zu tiles, %d/%d/%d/%d with up to 16/32/48/64 columns\n", s.n, ntok, ts.size(), h[0], h[1], h[2], h[3]);
        kfn f[6]; 
        switch (s.t) {
#define F(T) f[0] = kepler_mmid_gemm<T>; f[1] = mmid_new<T, 0>; f[2] = f[3] = mmid_new<T, 1>; f[4] = f[5] = mmid_k16<T>
            case GGML_TYPE_IQ4_XS: F(GGML_TYPE_IQ4_XS); break;
            case GGML_TYPE_Q4_K:   F(GGML_TYPE_Q4_K); break;
            default:               F(GGML_TYPE_Q5_K); break;
        }
        const char * nm[6] = {"production", "banks + no local memory", "+ rows over idle warps", "  8-byte banks", "16 k per step", "  8-byte banks"};
        for (int v = 0; v < 6; ++v) { CK(cudaFuncSetSharedMemConfig(f[v], v == 3 || v == 5 ? cudaSharedMemBankSizeEightByte : cudaSharedMemBankSizeFourByte));
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float best = 1e9;
            CK(cudaMemset(dd, 0, nd_*4));
            for (int r = 0; r < 5; ++r) { cudaEventRecord(a);
                f[v]<<<dim3((s.N + 63)/64, ts.size()), 128>>>(dw, dx, dd, dis, did, dts, s.K, s.N, rs, es, s.K, s.N, (int64_t) s.N*U, U, ntok);
                CK(cudaGetLastError()); cudaEventRecord(b); CK(cudaEventSynchronize(b)); float ms; cudaEventElapsedTime(&ms, a, b); best = std::min(best, ms); }
            std::vector<uint32_t> o(nd_); CK(cudaMemcpy(o.data(), dd, nd_*4, cudaMemcpyDeviceToHost)); uint64_t hs = 1469598103934665603ull; for (uint32_t q : o) hs = (hs ^ q)*1099511628211ull;
            printf("  %-26s %7.3f ms  out %016llx\n", nm[v], best, (unsigned long long) hs);
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dd); cudaFree(dis); cudaFree(did); cudaFree(dts);
    }
}
