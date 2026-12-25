// exact top 512 of the indexer scores: counters packed in pairs and reduce-scatter against 16 full reductions per digit
#include "tk.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
typedef void (*kfn)(const float *, int *, int, int);
int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); printf("== %s\n", p.name);
    std::mt19937 rng(7); std::normal_distribution<float> nd(0, 1); const int k = 512; bool ok = true;
    for (int nc : {600, 2048, 3072, 3075, 5001, 8192, 24640}) for (int nr : {2, 1024}) for (int kind = 0; kind < 3; ++kind) {
        std::vector<float> x((size_t) nc*nr); // 0 scores, 1 many ties, 2 constant
        for (auto & v : x) v = kind == 0 ? 3 + nd(rng) : kind == 1 ? floorf(nd(rng)*3) : 1.0f;
        float * dx; int * dd; CK(cudaMalloc(&dx, x.size()*4)); CK(cudaMalloc(&dd, (size_t) nr*k*4)); CK(cudaMemcpy(dx, x.data(), x.size()*4, cudaMemcpyHostToDevice));
        const bool staged = nc*4 <= 40000; const size_t sm = staged ? nc*4 : 0;
        std::vector<int> o[4]; float t[4] = {}; int nv = 0;
        kfn f[4] = {staged ? old::k_top_k_r16_oneblock<512, true> : old::k_top_k_r16_oneblock<512, false>, staged ? nw::k_top_k_r16_oneblock<512, true> : nw::k_top_k_r16_oneblock<512, false>, old::k_top_k_sampled, nw::k_top_k_sampled};
        for (int v = 0; v < (nc >= 3072 ? 4 : 2); ++v, ++nv) { cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); t[v] = 1e9; CK(cudaMemset(dd, 255, (size_t) nr*k*4)); const int n = nr == 2 ? 20 : 1;
            for (int r = 0; r < 4; ++r) { cudaEventRecord(a); for (int i = 0; i < n; ++i) f[v]<<<nr, 512, v < 2 ? sm : 0>>>(dx, dd, nc, k); cudaEventRecord(b); CK(cudaEventSynchronize(b)); CK(cudaGetLastError()); float ms; cudaEventElapsedTime(&ms, a, b); t[v] = std::min(t[v], ms/n); }
            o[v].resize((size_t) nr*k); CK(cudaMemcpy(o[v].data(), dd, o[v].size()*4, cudaMemcpyDeviceToHost)); ok &= o[v] == o[0]; }
        if (kind == 0) printf("%5d columns x %4d: one block %8.4f -> %8.4f ms", nc, nr, t[0], t[1]), nv > 2 ? printf(", sampled %8.4f -> %8.4f ms\n", t[2], t[3]) : printf("\n");
        cudaFree(dx); cudaFree(dd); }
    printf("same columns everywhere: %s\n", ok ? "yes" : "NO");
}
