// VRAM test: fill all free memory with a pattern, read it back several times, count and locate wrong words
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%d %s\n", __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
__device__ __forceinline__ uint32_t pat(uint64_t i, uint32_t s, int m) {
    if (m == 0) return s & 1 ? 0xFFFFFFFFu : 0u;
    if (m == 1) return ((i + s) & 1) ? 0xAAAAAAAAu : 0x55555555u;
    uint64_t z = i*0x9E3779B97F4A7C15ull + s*0xBF58476D1CE4E5B9ull; z ^= z >> 31; z *= 0x94D049BB133111EBull; return (uint32_t) (z >> 29);
}
__global__ void wr(uint32_t * p, uint64_t n, uint64_t b, uint32_t s, int m) { for (uint64_t i = blockIdx.x*256ull + threadIdx.x; i < n; i += gridDim.x*256ull) p[i] = pat(b + i, s, m); }
__global__ void rd(const uint32_t * p, uint64_t n, uint64_t b, uint32_t s, int m, uint32_t * bad) {
    for (uint64_t i = blockIdx.x*256ull + threadIdx.x; i < n; i += gridDim.x*256ull) { const uint32_t v = p[i], w = pat(b + i, s, m);
        if (v != w) { const uint32_t k = atomicAdd(bad, 1); if (k < 8) { bad[1 + 3*k] = (uint32_t) ((b + i) >> 8); bad[2 + 3*k] = v; bad[3 + 3*k] = w; } } }
}
int main(int c, char ** v) {
    const int passes = c > 1 ? atoi(v[1]) : 4; cudaDeviceProp d; CK(cudaGetDeviceProperties(&d, 0));
    const size_t CH = 256u << 20; std::vector<uint32_t *> q; uint32_t * bad; CK(cudaMalloc(&bad, 256));
    for (;;) { uint32_t * p; if (cudaMalloc(&p, CH) != cudaSuccess) break; q.push_back(p); }
    const uint64_t n = CH/4; unsigned long long tot = 0;
    for (int ps = 0; ps < passes; ++ps) for (int m = 0; m < 3; ++m) for (uint32_t s = 2*ps; s < 2*ps + 2u; ++s) {
        CK(cudaMemset(bad, 0, 256));
        for (size_t k = 0; k < q.size(); ++k) wr<<<240, 256>>>(q[k], n, k*n, s, m);
        for (int r = 0; r < 3; ++r) for (size_t k = 0; k < q.size(); ++k) rd<<<240, 256>>>(q[k], n, k*n, s, m, bad);
        uint32_t h[64]; CK(cudaMemcpy(h, bad, 256, cudaMemcpyDeviceToHost)); tot += h[0];
        if (h[0]) { printf("%s pattern %d/%u: %u wrong reads;", d.name, m, s, h[0]); for (uint32_t k = 0; k < h[0] && k < 8; ++k) printf(" @%uKiB %08x want %08x", h[1 + 3*k], h[2 + 3*k], h[3 + 3*k]); puts(""); }
    }
    printf("%s: %zu MiB tested, %d patterns x 3 reads, %llu wrong reads\n", d.name, q.size()*256, passes*6, tot);
}
