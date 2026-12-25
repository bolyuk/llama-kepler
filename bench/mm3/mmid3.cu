// grouped expert GEMM of the prefill, taken apart: fixed cost per tile and which part of the loop it is
#include "abl.cuh"
#include <algorithm>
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
    CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dx, x.size()*4)); CK(cudaMalloc(&dd, (size_t) ntok*U*N*4)); CK(cudaMalloc(&dis, ntok*U*4)); CK(cudaMalloc(&did, ntok*U*4)); CK(cudaMalloc(&dts, E*16));
    CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, x.data(), x.size()*4, cudaMemcpyHostToDevice));
    kfn f[] = {kepler_mmid_gemm<T>, mmid_abl<T, 1>, mmid_abl<T, 2>, mmid_abl<T, 4>, mmid_abl<T, 8>, mmid_abl<T, 1|8>, mmid_abl<T, 1|2|8>, mmid_abl<T, 1|2|4|8>};
    const char * nm[] = {"production", "no weight loads", "no dequantisation", "no multiply", "no x loads", "no loads", "no loads, no deq", "stores + barriers only"};
    printf("%s, ms per 256 tiles\n%-26s", n, "columns"); for (int c : {1, 8, 16, 32, 48, 64}) printf("%8d", c); printf("\n");
    for (int v = 0; v < 8; ++v) { printf("  %-24s", nm[v]);
        for (int c : {1, 8, 16, 32, 48, 64}) {
            std::vector<int32_t> is(ntok*U), id(ntok*U); std::vector<ggml_cuda_mm_id_tile_spec> ts;
            for (int e = 0; e < E; ++e) { for (int i = 0; i < c; ++i) { const int o = e*c + i; id[o] = (o*2654435761u) % (unsigned) (ntok*U); is[o] = K == 2048 ? id[o]/U : id[o]; } ts.push_back({e, e*c, e*c + c, 0}); }
            CK(cudaMemcpy(dis, is.data(), is.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(did, id.data(), id.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dts, ts.data(), ts.size()*16, cudaMemcpyHostToDevice));
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float best = 1e9;
            for (int r = 0; r < 4; ++r) { cudaEventRecord(a);
                f[v]<<<dim3((N + 63)/64, E), 128>>>(dw, dx, dd, dis, did, dts, K, N, rs, es, K, N, (int64_t) N*U, U, ntok);
                CK(cudaGetLastError()); cudaEventRecord(b); CK(cudaEventSynchronize(b)); float ms; cudaEventElapsedTime(&ms, a, b); best = std::min(best, ms); }
            printf("%8.3f", best); fflush(stdout);
        }
        printf("\n"); }
    cudaFree(dw); cudaFree(dx); cudaFree(dd); cudaFree(dis); cudaFree(did); cudaFree(dts);
}
int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); printf("== %s\n", p.name);
    run<GGML_TYPE_IQ4_XS>("gate/up iq4_xs 2048x256", 2048, 256, 136);
    run<GGML_TYPE_Q4_K>("down q4_K 256x2048", 256, 2048, 144);
}
