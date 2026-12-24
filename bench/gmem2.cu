// Device memory of a cudaGraphExec: same kernel repeated against different kernels, small and large code, few and many blocks. bench: gmem2 [device]
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <utility>
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
struct args { float * p; long v[24]; };
template <int K, int SM> __global__ void work(const args a) { // K: a different function each, SM: bytes of shared memory
    __shared__ float sm[SM/4 + 1]; float s = K; for (int i = 0; i < 24; ++i) s += a.v[i]*(K + 1); if (SM) { sm[threadIdx.x % (SM/4 + 1)] = s; __syncthreads(); s += sm[(threadIdx.x*7) % (SM/4 + 1)]; } if (s == 1.5f) a.p[threadIdx.x] = s; }
template <int K, int SM> static void go(cudaStream_t s, float * p, int g, int b) { args a = {}; a.p = p; work<K, SM><<<g, b, 0, s>>>(a); }
using fn = void (*)(cudaStream_t, float *, int, int);
template <int SM, int... I> static std::vector<fn> tab(std::integer_sequence<int, I...>) { return { go<I, SM>... }; }
static size_t freemem() { size_t f, t; CK(cudaMemGetInfo(&f, &t)); return f; }
int main(int c, char ** v) {
    CK(cudaSetDevice(c > 1 ? atoi(v[1]) : 0)); cudaStream_t s; CK(cudaStreamCreate(&s)); float * p; CK(cudaMalloc(&p, 4096));
    const auto T0 = tab<0>(std::make_integer_sequence<int, 32>()), T1 = tab<8192>(std::make_integer_sequence<int, 32>());
    for (auto f : T0) f(s, p, 1, 64); for (auto f : T1) f(s, p, 1, 64); CK(cudaDeviceSynchronize());
    auto test = [&](const char * n, const std::vector<fn> & T, int distinct, int nk, int g, int b) {
        const int N = 48; std::vector<cudaGraphExec_t> e(N); const size_t f0 = freemem();
        for (int i = 0; i < N; ++i) {
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed)); for (int k = 0; k < nk; ++k) T[(k*distinct/nk + (distinct > 1 ? i : 0)) % 32](s, p, g, b);
            cudaGraph_t q; CK(cudaStreamEndCapture(s, &q)); CK(cudaGraphInstantiate(&e[i], q, 0, 0, 0)); CK(cudaGraphDestroy(q)); CK(cudaGraphLaunch(e[i], s)); }
        CK(cudaDeviceSynchronize()); printf("%-34s %4d kernels, %2d different, grid %4d blk %3d: %7.1f KiB per graph\n", n, nk, distinct, g, b, (f0 - freemem())/1024.0/N); fflush(stdout);
        // not destroyed: the driver would reuse the memory for the next case
    };
    test("one function", T0, 1, 4, 15, 256); test("different functions", T0, 4, 4, 15, 256); test("one function, 8 KB shared", T1, 1, 4, 15, 256); test("different functions, 8 KB shared", T1, 4, 4, 15, 256);
    test("one function, large grid", T0, 1, 4, 1024, 64); test("one function", T0, 1, 80, 15, 256); test("different functions", T0, 20, 80, 15, 256); test("different functions, 8 KB shared", T1, 20, 80, 15, 256);
}
