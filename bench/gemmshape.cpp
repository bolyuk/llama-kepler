// cuBLAS SGEMM on Kepler: rate by shape and orientation, for the dense weights of a prompt batch.
// ggml computes C(m,n) = A(k,m)^T * B(k,n), m = rows of the weight, n = tokens. Variants: weight rows padded or split, weight stored
// transposed (op N), and the transposed product C^T(n,m) = B^T * A.
// Build: g++ -O2 -std=c++17 -I$C/include gemmshape.cpp -o gemmshape -L$C/lib -lcudart -lcublas ; usage: gemmshape [device]
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

static cublasHandle_t h;
static float *A, *B, *C;

static double run(cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, int lda, int ldb, int ldc, const float * a, const float * b) {
    const float one = 1, zero = 0;
    std::vector<double> t;
    for (int r = 0; r < 12; ++r) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        const cublasStatus_t st = cublasSgemm(h, ta, tb, m, n, k, &one, a, lda, b, ldb, &zero, C, ldc);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        if (st) { printf("cublas error %d\n", st); exit(1); }
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        t.push_back(ms);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    std::sort(t.begin(), t.end());
    return t[t.size()/2];
}

int main(int argc, char ** argv) {
    cudaSetDevice(argc > 1 ? atoi(argv[1]) : 0);
    cudaDeviceProp p; cudaGetDeviceProperties(&p, argc > 1 ? atoi(argv[1]) : 0);
    printf("%s\n", p.name);
    cublasCreate(&h);
    const size_t sz = (size_t) 8192*8192*sizeof(float);
    cudaMalloc(&A, sz); cudaMalloc(&B, sz); cudaMalloc(&C, sz);
    cudaMemset(A, 0, sz); cudaMemset(B, 0, sz);
    const auto T = CUBLAS_OP_T, N = CUBLAS_OP_N;
    struct { int m, k; } S[] = { {260, 8192}, {256, 8192}, {264, 8192}, {288, 8192}, {320, 8192}, {384, 8192}, {512, 8192}, {4, 8192}, {8192, 256}, {256, 2048}, {128, 2048}, {32, 2048},
                                 {512, 2048}, {2048, 256}, {2048, 2048}, {4096, 2048}, {6144, 2048}, {8192, 2048} };
    printf("%5s %5s %5s | ms (gflops): %-16s %-16s %-16s %-16s\n", "m", "k", "n", "ggml: A'B", "AB (A stored T)", "C' = B'A", "C' = B'A'");
    for (int n : { 1024, 2048 }) {
        for (auto s : S) {
            const int m = s.m, k = s.k;
            const double f = 2e-6*m*n*k;
            const double t[4] = { run(T, N, m, n, k, k, k, m, A, B), run(N, N, m, n, k, m, k, m, A, B), run(T, N, n, m, k, k, k, n, B, A), run(T, T, n, m, k, k, m, n, B, A) };
            printf("%5d %5d %5d |", m, k, n);
            for (double x : t) printf(" %7.3f (%4.0f)  ", x, f/x);
            printf("\n");
        }
    }
}
