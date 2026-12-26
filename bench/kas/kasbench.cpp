// A36: the ready-made KeplerAs SGEMM kernels (Zhang et al., PPoPP'17, /opt/llm/kepleras) against cuBLAS on the shapes of our prompts.
// g++ -O2 -I$CUDA/include kasbench.cpp -L$CUDA/lib64 -lcudart -lcublas -lcuda ; kasbench <TN dir>
// Their form: A is M x K, B is N x K (first index contiguous), C is M x N with N contiguous. For dst[token][row]: A = x transposed (M = tokens), B = weights.
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#define CK(x) do { int e_ = (int) (x); if (e_) { printf("error %d in %s\n", e_, #x); exit(1); } } while (0)
template <class F> static double ms(F f, int n = 10) {
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); f(); double best = 1e9;
    for (int r = 0; r < 3; ++r) { CK(cudaDeviceSynchronize()); CK(cudaEventRecord(a)); for (int i = 0; i < n; ++i) f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float t; CK(cudaEventElapsedTime(&t, a, b)); best = std::min(best, (double) t/n); }
    return best;
}
int main(int argc, char ** argv) {
    const std::string dir = argv[1]; int nd; CK(cudaGetDeviceCount(&nd));
    for (int d = 0; d < nd; ++d) {
        CK(cudaSetDevice(d)); cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, d)); float * dummy; CK(cudaMalloc(&dummy, 4096));
        printf("== device %d: %s cc %d.%d\n", d, p.name, p.major, p.minor);
        CUmodule m192, m128; CUfunction f192, f128;
        CK(cuModuleLoad(&m192, (dir + "/12x12/sgemm_tn_192x192.cubin").c_str())); CK(cuModuleGetFunction(&f192, m192, "sgemm_tn_192x192"));
        CK(cuModuleLoad(&m128, (dir + "/8x8/sgemm_tn_128x128.cubin").c_str()));   CK(cuModuleGetFunction(&f128, m128, "sgemm_tn_128x128"));
        cublasHandle_t h; CK(cublasCreate(&h));
        for (auto s : std::vector<std::vector<int>>{ {1024, 6144, 2048}, {1024, 4096, 2048}, {1024, 2048, 2048}, {512, 6144, 2048}, {1024, 256, 2048}, {1152, 6144, 2048}, {3072, 3072, 3072} }) {
            const int T = s[0], R = s[1], K = s[2]; const size_t Rp = R + 256, Tp = T + 256; // padding: tiles write past the end
            std::vector<float> X((size_t) T*K), W((size_t) R*K); srand(1); for (auto & v : X) v = rand()/(float) RAND_MAX - 0.5f; for (auto & v : W) v = rand()/(float) RAND_MAX - 0.5f;
            float *x, *w, *xt, *wt, *c, *o; CK(cudaMalloc(&x, Tp*K*4)); CK(cudaMalloc(&xt, Tp*K*4)); CK(cudaMalloc(&w, Rp*K*4)); CK(cudaMalloc(&wt, Rp*K*4)); CK(cudaMalloc(&c, Tp*Rp*4)); CK(cudaMalloc(&o, Tp*Rp*4));
            CK(cudaMemcpy(x, X.data(), X.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(w, W.data(), W.size()*4, cudaMemcpyHostToDevice)); // x[t*K + k], w[r*K + k]
            { std::vector<float> q(X.size()); for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) q[(size_t) k*T + t] = X[(size_t) t*K + k]; CK(cudaMemcpy(xt, q.data(), q.size()*4, cudaMemcpyHostToDevice)); }
            { std::vector<float> q(W.size()); for (int r = 0; r < R; ++r) for (int k = 0; k < K; ++k) q[(size_t) k*R + r] = W[(size_t) r*K + k]; CK(cudaMemcpy(wt, q.data(), q.size()*4, cudaMemcpyHostToDevice)); }
            const float one = 1, zero = 0; double best = 1e9; const char * bn = "";
            struct { const char * n; bool tw, tx; } forms[4] = { {"W,x", false, false}, {"W',x", true, false}, {"W,x'", false, true}, {"W',x'", true, true} };
            printf("%5d x %5d x %5d |", R, T, K);
            for (auto & f : forms) {
                auto run = [&] { CK(cublasSgemm(h, f.tw ? CUBLAS_OP_N : CUBLAS_OP_T, f.tx ? CUBLAS_OP_T : CUBLAS_OP_N, R, T, K, &one, f.tw ? wt : w, f.tw ? R : K, f.tx ? xt : x, f.tx ? T : K, &zero, o, R)); };
                const double t = ms(run); if (t < best) { best = t; bn = f.n; } printf(" %s %.3f", f.n, t); }
            const double fl = 2.0*R*T*K/1e6; printf(" | best %s %.3f ms %.0f GFLOP/s", bn, best, fl/best);
            std::vector<float> ref((size_t) R*T), got(ref.size()); CK(cudaMemcpy(ref.data(), o, ref.size()*4, cudaMemcpyDeviceToHost));
            for (int tile : {192, 128}) {
                int mul = tile == 192 ? 16 : 32, lda = T*mul, ldb = R*mul, ldc = R, M = T, N = R, k = K, flags = 0, z0 = 0, z1 = 0, z2 = 0; float al = 1, be = 0; int loops = 1; float * nul = nullptr;
                CK(cudaMemset(c, 0, Tp*Rp*4));
                void * dbg = nullptr; void * P[] = { &nul, &xt, &wt, &c, &lda, &ldb, &ldc, &M, &N, &k, &al, &be, &flags, &z0, &z1, &z2, tile == 192 ? (void *) &dbg : (void *) &loops };
                const double t = ms([&] { CK(cuLaunchKernel(tile == 192 ? f192 : f128, 1, (T + tile - 1)/tile, (R + tile - 1)/tile, 256, 1, 1, 0, 0, P, 0)); });
                CK(cudaMemcpy(got.data(), c, got.size()*4, cudaMemcpyDeviceToHost)); double e = 0, n = 0; for (size_t i = 0; i < got.size(); ++i) { e += (got[i]-ref[i])*(double) (got[i]-ref[i]); n += ref[i]*(double) ref[i]; }
                printf(" | kas%d %.3f ms %.0f (%+.1f %%, err %.1e)", tile, t, fl/t, 100*(best/t - 1), std::sqrt(e/n));
            }
            printf("\n"); fflush(stdout); for (float * q : {x, xt, w, wt, c, o}) cudaFree(q);
        }
    }
}
