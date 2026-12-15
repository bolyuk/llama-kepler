// read n chunks of `chunk` bytes from a big buffer, chunk i at offset off[i]; one block per 2KB slice of a chunk
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
__global__ void rd(const uint4 * __restrict__ buf, const long long * off, int chunk16, float * out) {
    const int c = blockIdx.y;
    const uint4 * p = buf + off[c] / 16;
    uint32_t acc = 0;
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < chunk16; i += gridDim.x*blockDim.x) {
        uint4 v = __ldg(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) out[0] = 1.0f;
}
int main(int argc, char ** argv) {
    const size_t total = 1400ull << 20;      // ~ 10 layers of expert tensors
    const int chunk = 557056, n = 8;
    uint4 * buf; cudaMalloc(&buf, total); cudaMemset(buf, 1, total);
    long long * doff; cudaMalloc(&doff, 64*8); float * out; cudaMalloc(&out, 4);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    srand(1);
    for (int mode = 0; mode < 3; ++mode) {
        const int iters = 2000;
        std::vector<std::vector<long long>> sets(iters, std::vector<long long>(n));
        for (int it = 0; it < iters; ++it) for (int i = 0; i < n; ++i) {
            long long o;
            if (mode == 0) o = (long long) i*chunk;                                   // same 8 contiguous chunks every time
            else if (mode == 1) o = (long long) (rand() % 256) * chunk;              // random experts of one 142 MB tensor
            else o = (long long) (rand() % ((total - chunk) / chunk)) * chunk;        // random over 1.4 GB
            sets[it][i] = o;
        }
        std::vector<long long> all; for (auto & s : sets) all.insert(all.end(), s.begin(), s.end());
        long long * dall; cudaMalloc(&dall, all.size()*8); cudaMemcpy(dall, all.data(), all.size()*8, cudaMemcpyHostToDevice);
        dim3 grid(atoi(argc > 1 ? argv[1] : "16"), n);
        for (int it = 0; it < 50; ++it) rd<<<grid, 256>>>(buf, dall + (it%iters)*n, chunk/16, out);
        cudaEventRecord(e0);
        for (int it = 0; it < iters; ++it) rd<<<grid, 256>>>(buf, dall + it*n, chunk/16, out);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        printf("mode %d grid.x %d: %.2f us/launch, %.1f GB/s\n", mode, grid.x, 1000*ms/iters, (double) n*chunk*iters/(ms*1e6));
        cudaFree(dall);
    }
    // empty-ish launch cost
    cudaEventRecord(e0);
    for (int it = 0; it < 2000; ++it) rd<<<dim3(1,1), 32>>>(buf, doff, 0, out);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1); printf("empty launch: %.2f us\n", 1000*ms/2000);
}
