// K/V of the sparse attention in pinned host RAM: how long does one layer need to read its ~2051 selected cells (544 bytes per cell, layer and
// card: q8_0 K + V)? Zero copy from the kernel, one and both cards at once, 1 and 2 queries, against the same read from VRAM.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
#include <algorithm>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static constexpr int CELL = 544, NSEL = 2051, NCELL = 262144, NSETS = 32;
// one warp per cell, 34 x 16 bytes; dst = gather into VRAM, else only a checksum
template <bool CV>
static __global__ void rd(const char * kv, const int * sel, const int n, uint4 * dst, uint32_t * sum) {
    const int c = blockIdx.x*(blockDim.x/32) + threadIdx.x/32, lane = threadIdx.x & 31;
    if (c >= n) return;
    const uint4 * p = (const uint4 *) (kv + (size_t) sel[c]*CELL);
    uint32_t s = 0;
    for (int i = lane; i < CELL/16; i += 32) {
        uint4 v;
        if (CV) asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i)); // no reuse of old lines
        else v = p[i];
        s += v.x ^ v.y ^ v.z ^ v.w;
        if (dst) dst[c*(CELL/16) + i] = v;
    }
    if (s) atomicAdd(sum, s);
}
int main() {
    char * h; CK(cudaHostAlloc(&h, (size_t) NCELL*CELL, cudaHostAllocPortable | cudaHostAllocMapped));
    for (size_t i = 0; i < (size_t) NCELL*CELL/4; ++i) ((uint32_t *) h)[i] = (uint32_t) (i*2654435761u);
    int nd; CK(cudaGetDeviceCount(&nd)); cudaStream_t st[2]; int * sel[2]; uint4 * dst[2]; uint32_t * sum[2]; char * vr[2], * hd[2];
    srand(1); std::vector<int> hs(NSETS*NSEL*2); uint32_t want = 0;
    for (int s = 0; s < NSETS*2; ++s) { // selected cells: the newest 256 and random ones, sorted (as top-k over blocks would give)
        std::vector<int> v(NSEL); for (int i = 0; i < NSEL; ++i) v[i] = i < 256 ? NCELL - 1 - i : (int) (((long long) rand()*32768 + rand()) % (NCELL - 256));
        std::sort(v.begin(), v.end()); memcpy(&hs[s*NSEL], v.data(), NSEL*4);
    }
    for (int c = 0; c < NSEL; ++c) for (int i = 0; i < CELL/4; ++i) want ^= 0, want += 0;
    for (int d = 0; d < nd; ++d) {
        CK(cudaSetDevice(d)); CK(cudaStreamCreate(&st[d])); CK(cudaMalloc(&sel[d], hs.size()*4)); CK(cudaMemcpy(sel[d], hs.data(), hs.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dst[d], 2*NSEL*CELL)); CK(cudaMalloc(&sum[d], 4)); CK(cudaMemset(sum[d], 0, 4)); CK(cudaMalloc(&vr[d], (size_t) NCELL*CELL)); CK(cudaMemcpy(vr[d], h, (size_t) NCELL*CELL, cudaMemcpyHostToDevice));
        CK(cudaHostGetDevicePointer(&hd[d], h, 0)); cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, d)); printf("dev %d %s\n", d, p.name);
    }
    auto time = [&](int mask, auto f) { double best = 1e9; const int N = 64;
        for (int r = 0; r < 5; ++r) {
            for (int d = 0; d < nd; ++d) if (mask >> d & 1) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(st[d])); }
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < N; ++i) for (int d = 0; d < nd; ++d) if (mask >> d & 1) { CK(cudaSetDevice(d)); f(d, i); }
            for (int d = 0; d < nd; ++d) if (mask >> d & 1) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(st[d])); }
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/N);
        } return best; };
    const double mb = NSEL*CELL/1e6; // per query
    for (int q = 1; q <= 2; ++q) for (int wpb : {4, 8, 16}) {
        const int n = q*NSEL, g = (n + wpb - 1)/wpb; printf("%d quer%s, %2d cells per block (%.2f MB)\n", q, q == 1 ? "y" : "ies", wpb, q*mb);
        for (int m = 1; m <= 3; ++m) {
            const double z = time(m, [&](int d, int i) { rd<true><<<g, wpb*32, 0, st[d]>>>(hd[d], sel[d] + (i % NSETS)*2*NSEL, n, nullptr, sum[d]); });
            const double ga = time(m, [&](int d, int i) { rd<true><<<g, wpb*32, 0, st[d]>>>(hd[d], sel[d] + (i % NSETS)*2*NSEL, n, dst[d], sum[d]); });
            const double v = time(m, [&](int d, int i) { rd<false><<<g, wpb*32, 0, st[d]>>>(vr[d], sel[d] + (i % NSETS)*2*NSEL, n, nullptr, sum[d]); });
            printf("  %-9s host zero copy %7.1f us (%.2f GB/s per card)   gather into VRAM %7.1f us   from VRAM %6.1f us\n", m == 1 ? "card 0" : m == 2 ? "card 1" : "both", z, q*mb*1e3/z, ga, v);
        }
    }
}
