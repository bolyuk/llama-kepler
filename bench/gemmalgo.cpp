// A10: does another algorithm of cublasGemmEx beat the default SGEMM for the dense weights of a prompt batch? usage: gemmalgo [device]
// Build: g++ -O2 -std=c++17 -I$C/include gemmalgo.cpp -o gemmalgo -L$C/lib -lcudart -lcublas
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
static cublasHandle_t h; static float *A, *B, *C;
// algo -2: cublasSgemm. returns the median in ms, or -status
static double run(cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, int lda, int ldb, int ldc, const float * a, const float * b, int algo) {
    const float one = 1, zero = 0; std::vector<double> t;
    for (int r = 0; r < 12; ++r) {
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventRecord(e0);
        const cublasStatus_t st = algo == -2 ? cublasSgemm(h, ta, tb, m, n, k, &one, a, lda, b, ldb, &zero, C, ldc)
            : cublasGemmEx(h, ta, tb, m, n, k, &one, a, CUDA_R_32F, lda, b, CUDA_R_32F, ldb, &zero, C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, (cublasGemmAlgo_t) algo);
        cudaEventRecord(e1); cudaEventSynchronize(e1); float ms = 0; cudaEventElapsedTime(&ms, e0, e1); cudaEventDestroy(e0); cudaEventDestroy(e1);
        if (st) return -(double) st;
        t.push_back(ms);
    }
    std::sort(t.begin(), t.end()); return t[t.size()/2];
}
int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0; cudaSetDevice(dev); cudaDeviceProp p; cudaGetDeviceProperties(&p, dev); printf("%s\n", p.name);
    cublasCreate(&h); const size_t sz = (size_t) 8192*2048*sizeof(float);
    cudaMalloc(&A, sz); cudaMalloc(&B, sz); cudaMalloc(&C, sz); cudaMemset(A, 0, sz); cudaMemset(B, 0, sz);
    const auto T = CUBLAS_OP_T, N = CUBLAS_OP_N; const int n = 1024;
    struct { int m, k; } S[] = { {2048, 2048}, {256, 8192}, {512, 8192}, {8192, 256}, {4096, 2048}, {512, 2048} };
    for (auto s : S) {
        const int m = s.m, k = s.k; const char * nm[3] = { "A'B", "AB (A stored T)", "C' = B'A'" };
        for (int v = 0; v < 3; ++v) {
            auto f = [&](int a) { return v == 0 ? run(T, N, m, n, k, k, k, m, A, B, a) : v == 1 ? run(N, N, m, n, k, m, k, m, A, B, a) : run(T, T, n, m, k, k, m, n, B, A, a); };
            const double base = f(-2); double best = 1e9; int ba = 0; int bad = 0, err = 0;
            for (int a = -1; a <= 23; ++a) { const double x = f(a); if (x < 0) { bad++; err = (int) -x; } else if (x < best) { best = x; ba = a; } }
            printf("m %5d k %5d n %d %-16s sgemm %.3f ms | ", m, k, n, nm[v], base);
            if (best < 1e9) printf("best algo %d: %.3f ms (%+.1f %%)", ba, best, 100*(best/base - 1)); if (bad) printf("  %d of 25 refused (status %d)", bad, err); printf("\n");
        }
    }
}
