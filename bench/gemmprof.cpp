// GPU time of the cuBLAS SGEMMs, which kprof3 does not see (cuBLAS launches through its own static runtime).
// LD_PRELOAD: an event before and after each cublasSgemm on the stream of its handle, summed per device and shape, printed at exit.
// Build: g++ -O2 -shared -fPIC -I$CUDA/include gemmprof.cpp -o gemmprof.so -L$CUDA/lib64 -lcudart -ldl
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

typedef std::tuple<int, int, int, int> key; // device, m, n, k
struct rec { key id; cudaEvent_t a, b; };
static std::vector<rec> pending;
static std::map<int, std::vector<cudaEvent_t>> pool;
static std::map<key, std::pair<long, double>> acc;
static std::mutex mtx;

static cudaEvent_t get(int d) {
    auto & p = pool[d];
    if (p.empty()) {
        cudaEvent_t e;
        cudaEventCreate(&e);
        return e;
    }
    cudaEvent_t e = p.back();
    p.pop_back();
    return e;
}

static void drain(bool block) {
    size_t keep = 0;
    for (auto & r : pending) {
        if (block) {
            cudaEventSynchronize(r.b);
        } else if (cudaEventQuery(r.b) != cudaSuccess) {
            pending[keep++] = r;
            continue;
        }
        float ms = 0;
        cudaEventElapsedTime(&ms, r.a, r.b);
        auto & x = acc[r.id];
        x.first++;
        x.second += ms;
        pool[std::get<0>(r.id)].push_back(r.a);
        pool[std::get<0>(r.id)].push_back(r.b);
    }
    pending.resize(keep);
}

#undef cublasSgemm
extern "C" cublasStatus_t cublasSgemm_v2(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const float * alpha,
        const float * A, int lda, const float * B, int ldb, const float * beta, float * C, int ldc) {
    static auto real = (decltype(&cublasSgemm_v2)) dlsym(RTLD_NEXT, "cublasSgemm_v2");
    std::lock_guard<std::mutex> lock(mtx);
    int d = 0;
    cudaGetDevice(&d);
    cudaStream_t s;
    cublasGetStream_v2(h, &s);
    rec r = { key(d, m, n, k), get(d), get(d) };
    cudaEventRecord(r.a, s);
    const cublasStatus_t st = real(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    cudaEventRecord(r.b, s);
    pending.push_back(r);
    if (pending.size() > 512) {
        drain(false);
    }
    return st;
}

// the strided batches of patch 0100 show up with k = parts * k of one part and n negative
extern "C" cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const float * alpha,
        const float * A, int lda, long long sa, const float * B, int ldb, long long sb, const float * beta, float * C, int ldc, long long sc, int count) {
    static auto real = (decltype(&cublasSgemmStridedBatched)) dlsym(RTLD_NEXT, "cublasSgemmStridedBatched");
    std::lock_guard<std::mutex> lock(mtx);
    int d = 0;
    cudaGetDevice(&d);
    cudaStream_t s;
    cublasGetStream_v2(h, &s);
    rec r = { key(d, m, -n, k*count), get(d), get(d) };
    cudaEventRecord(r.a, s);
    const cublasStatus_t st = real(h, ta, tb, m, n, k, alpha, A, lda, sa, B, ldb, sb, beta, C, ldc, sc, count);
    cudaEventRecord(r.b, s);
    pending.push_back(r);
    return st;
}

__attribute__((destructor)) static void report() {
    drain(true);
    double sum[8] = {};
    for (auto & e : acc) {
        const auto [d, m, n, k] = e.first;
        const auto [c, ms] = e.second;
        sum[d & 7] += ms;
        fprintf(stderr, "GEMM dev %d m %5d n %5d k %5d calls %6ld ms %9.2f avg %7.3f gflops %7.1f\n", d, m, n, k, c, ms, ms/c, 2e-6*m*abs(n)*k*c/ms);
    }
    fprintf(stderr, "GEMM total ms: dev0 %.1f dev1 %.1f\n", sum[0], sum[1]);
}
