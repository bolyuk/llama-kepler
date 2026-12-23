// Narrow SGEMMs (few weight rows, long K) leave SMX idle: cuBLAS has too few blocks for 15 of them. Split K into equal parts and run them as one
// strided batch, C = sum of the parts (the sum itself is not timed here). Weight stored transposed (op N), see gemmshape.cpp.
// Build like gemmshape.cpp; usage: gemmsplit [device]
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0;
    cudaSetDevice(dev);
    cudaDeviceProp p; cudaGetDeviceProperties(&p, dev);
    printf("%s, %d SMX\n", p.name, p.multiProcessorCount);
    cublasHandle_t h; cublasCreate(&h);
    float *A, *B, *C;
    cudaMalloc(&A, (size_t) 8192*2048*4); cudaMalloc(&B, (size_t) 8192*2048*4); cudaMalloc(&C, (size_t) 8192*4096*4);
    cudaMemset(A, 0, (size_t) 8192*2048*4); cudaMemset(B, 0, (size_t) 8192*2048*4);
    const float one = 1, zero = 0;
    auto time = [&](auto f) {
        std::vector<double> t;
        for (int r = 0; r < 15; ++r) {
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            cudaEventRecord(a); if (f()) { printf("cublas error\n"); exit(1); } cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms); cudaEventDestroy(a); cudaEventDestroy(b);
        }
        std::sort(t.begin(), t.end());
        return t[t.size()/2];
    };
    const int n = 1024;
    struct { int m, k; } S[] = { {260, 8192}, {256, 8192}, {256, 2048}, {512, 2048}, {128, 2048}, {32, 2048}, {2048, 2048}, {8192, 256}, {2048, 256} };
    for (auto s : S) {
        const int lda = (s.m + 31)/32*32;
        printf("m %4d k %4d: one %.3f ms, parts:", s.m, s.k, time([&] { return cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, s.m, n, s.k, &one, A, lda, B, s.k, &zero, C, s.m); }));
        for (int c : {2, 4, 8, 16}) {
            const int kc = s.k/c;
            if (kc < 64 || (size_t) s.m*n*c > (size_t) 8192*4096) continue;
            printf("  %d: %.3f", c, time([&] { return cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, s.m, n, kc, &one, A, lda, (long long) lda*kc, B, s.k, kc, &zero, C, s.m, (long long) s.m*n, c); }));
        }
        // the same work with the tokens split instead: no sum needed
        printf("  | tokens split:");
        for (int c : {2, 4, 8}) {
            printf("  %d: %.3f", c, time([&] { return cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, s.m, n/c, s.k, &one, A, lda, 0, B, s.k, (long long) s.k*(n/c), &zero, C, s.m, (long long) s.m*(n/c), c); }));
        }
        printf("\n");
    }
}
