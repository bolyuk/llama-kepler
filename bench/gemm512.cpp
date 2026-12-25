// 256 x 8192 weight times 512 tokens: other operand forms and splits for the token-split hyper-connections. usage: gemm512 [device]
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char ** argv) {
    cudaSetDevice(argc > 1 ? atoi(argv[1]) : 0);
    cublasHandle_t h; cublasCreate(&h);
    float *A, *B, *C;
    cudaMalloc(&A, (size_t) 8192*1024*4); cudaMalloc(&B, (size_t) 8192*1024*4); cudaMalloc(&C, (size_t) 256*1024*4*64);
    cudaMemset(A, 0, (size_t) 8192*1024*4); cudaMemset(B, 0, (size_t) 8192*1024*4);
    const float one = 1, zero = 0;
    auto time = [&](auto f) { std::vector<double> t; for (int r = 0; r < 15; ++r) { cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            cudaEventRecord(a); if (f()) { printf("cublas error\n"); exit(1); } cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms); cudaEventDestroy(a); cudaEventDestroy(b); }
        std::sort(t.begin(), t.end()); return t[t.size()/2]; };
    const auto N = CUBLAS_OP_N, T = CUBLAS_OP_T;
    for (int n : {1024, 512}) for (int c : {1, 2, 4, 8, 16}) {
        const int m = 256, k = 8192, kc = k/c; const long long CS = (long long) m*n;
        printf("n %4d parts %2d:", n, c);
        printf("  A*B NN %.3f", time([&] { return cublasSgemmStridedBatched(h, N, N, m, n, kc, &one, A, m, (long long) m*kc, B, k, kc, &zero, C, m, CS, c); }));
        printf("  TN %.3f",     time([&] { return cublasSgemmStridedBatched(h, T, N, m, n, kc, &one, A, k, kc, B, k, kc, &zero, C, m, CS, c); }));
        printf("  B'*A' TT %.3f", time([&] { return cublasSgemmStridedBatched(h, T, T, n, m, kc, &one, B, k, kc, A, m, (long long) m*kc, &zero, C, n, CS, c); }));
        printf("  TN %.3f",     time([&] { return cublasSgemmStridedBatched(h, T, N, n, m, kc, &one, B, k, kc, A, k, kc, &zero, C, n, CS, c); }));
        printf("  NN (B transposed) %.3f", time([&] { return cublasSgemmStridedBatched(h, N, N, n, m, kc, &one, B, n, (long long) n*kc, A, k, kc, &zero, C, n, CS, c); }));
        printf("  NT %.3f\n",   time([&] { return cublasSgemmStridedBatched(h, N, T, n, m, kc, &one, B, n, (long long) n*kc, A, m, (long long) m*kc, &zero, C, n, CS, c); }));
        // pointer batch
        std::vector<const float *> pa, pb; std::vector<float *> pc; for (int i = 0; i < c; ++i) { pa.push_back(A + (size_t) m*kc*i); pb.push_back(B + kc*i); pc.push_back(C + CS*i); }
        void *da, *db, *dc; cudaMalloc(&da, 8*c); cudaMalloc(&db, 8*c); cudaMalloc(&dc, 8*c); cudaMemcpy(da, pa.data(), 8*c, cudaMemcpyHostToDevice); cudaMemcpy(db, pb.data(), 8*c, cudaMemcpyHostToDevice); cudaMemcpy(dc, pc.data(), 8*c, cudaMemcpyHostToDevice);
        printf("                   pointer batch %.3f\n", time([&] { return cublasSgemmBatched(h, N, N, m, n, kc, &one, (const float * const *) da, m, (const float * const *) db, k, &zero, (float * const *) dc, m, c); }));
        // c separate launches on two streams would need concurrency; one after the other:
        printf("                   separate calls %.3f\n", time([&] { int e = 0; for (int i = 0; i < c; ++i) e |= cublasSgemm(h, N, N, m, n, kc, &one, pa[i], m, pb[i], k, &zero, pc[i], m); return e; }));
    }
}
