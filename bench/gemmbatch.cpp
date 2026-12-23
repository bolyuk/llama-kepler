// Prompt batches: experts with many tokens as one cublasSgemmBatched over full tiles of W tokens (weights of the hot experts decoded to F32
// once). Rate per tile width against the grouped GEMM of the model (8192 pairs: 8.3 ms on the K40m, 6.3 on the K40c = 1.04 / 1.37 TFLOPS).
// Build: g++ -O2 -std=c++17 -I$C/include gemmbatch.cpp -o gemmbatch -L$C/lib -lcudart -lcublas ; usage: gemmbatch [device]
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0; cudaSetDevice(dev); cudaDeviceProp p; cudaGetDeviceProperties(&p, dev); printf("%s\n", p.name);
    cublasHandle_t h; cublasCreate(&h); const int ntok = 8192; float *A, *B, *C; void ** ptr;
    if (cudaMalloc(&A, 32ull*2048*256*4) || cudaMalloc(&B, (size_t) ntok*2048*4) || cudaMalloc(&C, (size_t) ntok*2048*4) || cudaMalloc(&ptr, 3*1024*8)) { puts("no memory"); return 1; }
    cudaMemset(A, 0, 32ull*2048*256*4); cudaMemset(B, 0, (size_t) ntok*2048*4);
    const float one = 1, zero = 0;
    struct { int m, k; } S[] = {{256, 2048}, {2048, 256}};
    for (auto s : S) for (auto ta : {CUBLAS_OP_N, CUBLAS_OP_T}) for (int w : {32, 64, 128, 256}) {
        const int nb = 80*64/w, E = std::min(30, nb); std::vector<void *> q(3*1024);
        for (int i = 0; i < nb; ++i) { q[i] = A + (size_t) (i % E)*2048*256; q[1024 + i] = B + (size_t) i*w*s.k; q[2048 + i] = C + (size_t) i*w*s.m; }
        cudaMemcpy(ptr, q.data(), q.size()*8, cudaMemcpyHostToDevice);
        std::vector<double> t; 
        for (int r = 0; r < 12; ++r) {
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a);
            auto st = cublasSgemmBatched(h, ta, CUBLAS_OP_N, s.m, w, s.k, &one, (const float * const *) ptr, ta == CUBLAS_OP_N ? s.m : s.k, (const float * const *) (ptr + 1024), s.k, &zero, (float * const *) (ptr + 2048), s.m, nb);
            cudaEventRecord(b); cudaEventSynchronize(b); if (st) { printf("cublas %d\n", st); return 1; }
            float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms); cudaEventDestroy(a); cudaEventDestroy(b);
        }
        std::sort(t.begin(), t.end());
        printf("m %4d k %4d op %c tiles %3d x %3d tokens: %6.3f ms %5.0f gflops\n", s.m, s.k, ta == CUBLAS_OP_N ? 'N' : 'T', nb, w, t[6], 2e-6*s.m*s.k*w*nb/t[6]);
    }
}
