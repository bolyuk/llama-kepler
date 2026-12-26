// A35: upper limit of one Strassen-Winograd level: 7 cuBLAS products of quarter size against the whole one, and the time of the 15 additions of
// quarter matrices as plain copies of the same number of bytes. No result is computed. build: like kasbench.cpp
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#define CK(x) do { int e_ = (int) (x); if (e_) { printf("error %d in %s\n", e_, #x); exit(1); } } while (0)
template <class F> static double ms(F f) { cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); f(); double best = 1e9;
    for (int r = 0; r < 5; ++r) { CK(cudaDeviceSynchronize()); CK(cudaEventRecord(a)); for (int i = 0; i < 5; ++i) f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float t; CK(cudaEventElapsedTime(&t, a, b)); best = std::min(best, t/5.0); } return best; }
int main() {
    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); cublasHandle_t h; CK(cublasCreate(&h)); printf("== device %d\n", d);
        for (auto & s : (int[3][3]) {{6144, 1024, 2048}, {4096, 1024, 2048}, {2048, 1024, 2048}}) {
            const int R = s[0], T = s[1], K = s[2]; float *w, *x, *o; CK(cudaMalloc(&w, (size_t) R*K*4)); CK(cudaMalloc(&x, (size_t) T*K*4)); CK(cudaMalloc(&o, (size_t) R*T*4));
            CK(cudaMemset(w, 0, (size_t) R*K*4)); CK(cudaMemset(x, 0, (size_t) T*K*4)); const float one = 1, zero = 0;
            const double full = ms([&] { CK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, R, T, K, &one, w, R, x, K, &zero, o, R)); });
            const double sub  = ms([&] { for (int i = 0; i < 7; ++i) CK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, R/2, T/2, K/2, &one, w, R/2, x, K/2, &zero, o, R/2)); });
            const double A = R/2.0*K/2*4, B = T/2.0*K/2*4, C = R/2.0*T/2*4, bytes = 3*(4*A + 4*B + 7*C); // two reads and a write each
            float *p, *q; const size_t n = 64 << 20; CK(cudaMalloc(&p, n)); CK(cudaMalloc(&q, n)); const double c = ms([&] { CK(cudaMemcpyAsync(p, q, n, cudaMemcpyDeviceToDevice, 0)); }); cudaFree(p); cudaFree(q);
            const double add = bytes/(2.0*n/c);
            printf("%d x %d x %d: whole %.3f ms, 7 quarters %.3f (%+.1f %%), additions %.0f MB = %.3f ms at %.0f GB/s -> %+.1f %%\n", R, T, K, full, sub, 100*(sub/full - 1), bytes/1e6, add, 2.0*n/c/1e6, 100*((sub + add)/full - 1));
            cudaFree(w); cudaFree(x); cudaFree(o); } } }
