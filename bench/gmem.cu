// Device memory of a cudaGraphExec by number of kernels, launch cost on the host, and whether a long graph launch blocks the host while its
// first kernel waits for something that comes later (both decide if one graph per pass can replace one per AllReduce). bench: gmem [device]
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
struct args { float * p; long v[24]; };
__global__ void work(const args a) { float s = 0; for (int i = 0; i < 24; ++i) s += a.v[i]; if (s == 1.5f) a.p[threadIdx.x] = s; }
__global__ void spin(const volatile int * f) { while (*f == 0) {} }
static size_t freemem() { size_t f, t; CK(cudaMemGetInfo(&f, &t)); return f; }
using clk = std::chrono::steady_clock;
static double us(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
static cudaGraphExec_t mk(cudaStream_t s, int nk, float * p, const int * flag, double * t_inst) {
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    args a = {}; a.p = p;
    if (flag) spin<<<1, 1, 0, s>>>(flag);
    for (int i = 0; i < nk; ++i) { a.v[0] = i; work<<<15, 256, 0, s>>>(a); }
    cudaGraph_t g; CK(cudaStreamEndCapture(s, &g)); cudaGraphExec_t e; auto t0 = clk::now(); CK(cudaGraphInstantiate(&e, g, 0, 0, 0)); if (t_inst) *t_inst = us(t0, clk::now()); CK(cudaGraphDestroy(g)); return e;
}
int main(int c, char ** v) {
    CK(cudaSetDevice(c > 1 ? atoi(v[1]) : 0)); cudaStream_t s; CK(cudaStreamCreate(&s)); float * p; CK(cudaMalloc(&p, 4096)); work<<<1, 256, 0, s>>>(args{p}); CK(cudaDeviceSynchronize());
    for (int nk : { 1, 4, 8, 16, 40, 80, 160, 320, 640 }) {
        const int n = nk <= 16 ? 64 : nk <= 80 ? 24 : 8; std::vector<cudaGraphExec_t> e; const size_t f0 = freemem(); double ti = 0;
        for (int i = 0; i < n; ++i) { double t; e.push_back(mk(s, nk, p, nullptr, &t)); ti += t; CK(cudaGraphLaunch(e.back(), s)); }
        CK(cudaDeviceSynchronize()); const size_t f1 = freemem();
        double best = 1e9; for (int r = 0; r < 20; ++r) { auto t0 = clk::now(); CK(cudaGraphLaunch(e[r % n], s)); best = std::min(best, us(t0, clk::now())); CK(cudaDeviceSynchronize()); }
        printf("%4d kernels: %7.1f KiB per executable (%d of them), instantiate %7.1f us, launch %7.1f us on the host\n", nk, (f0 - f1)/1024.0/n, n, ti/n, best); fflush(stdout);
        for (auto x : e) CK(cudaGraphExecDestroy(x));
    }
    int * h; CK(cudaHostAlloc(&h, 4096, cudaHostAllocMapped)); int * d; CK(cudaHostGetDevicePointer(&d, h, 0));
    for (int nk : { 80, 160, 320, 640, 900, 1200 }) { // a watchdog thread is not needed: the flag is set by the host only if the launch returns; a blocked launch hangs (run under timeout)
        *h = 0; cudaGraphExec_t e = mk(s, nk, p, d, nullptr); printf("launch of %d kernels behind a waiting one ... ", nk); fflush(stdout);
        auto t0 = clk::now(); CK(cudaGraphLaunch(e, s)); printf("returned after %.0f us\n", us(t0, clk::now())); fflush(stdout); *(volatile int *) h = 1; CK(cudaDeviceSynchronize()); CK(cudaGraphExecDestroy(e));
    }
}
