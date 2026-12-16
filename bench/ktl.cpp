// LD_PRELOAD timeline tracer: events around every cudaGraphLaunch / cudaLaunchKernel (outside capture), per device,
// converted to ms on a common clock (per-device reference event recorded at a synced host time).
// Env: KTL_OUT file, KTL_SKIP launches to ignore (warmup), KTL_N max records.
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <mutex>
#include <chrono>
#include <map>
struct R { int dev; int kind; const void * f; unsigned grid; cudaEvent_t a, b; double ta = -1, tb = -1; };
static size_t n_done = 0;
static void drain_ktl();
static std::vector<R> recs; static std::mutex mtx;
static long n_seen = 0, skip = -1, nmax = 200000;
static cudaEvent_t ref[8]; static double ref_host[8]; static bool have_ref[8];
static auto t0 = std::chrono::steady_clock::now();
static int cur_dev() { int d = 0; cudaGetDevice(&d); return d; }
static void ensure_ref(int d, cudaStream_t s) {
    if (have_ref[d]) return;
    cudaEventCreate(&ref[d]); cudaDeviceSynchronize();
    ref_host[d] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    cudaEventRecord(ref[d], 0); cudaEventSynchronize(ref[d]); have_ref[d] = true;
}
static bool want() {
    if (skip < 0) { const char * e = getenv("KTL_SKIP"); skip = e ? atol(e) : 0; const char * m = getenv("KTL_N"); if (m) nmax = atol(m); }
    return n_seen++ >= skip && (long) recs.size() < nmax;
}
typedef cudaError_t (*launch_t)(const void *, dim3, dim3, void **, size_t, cudaStream_t);
extern "C" cudaError_t cudaLaunchKernel(const void * f, dim3 g, dim3 b, void ** args, size_t sh, cudaStream_t s) {
    static launch_t real = (launch_t) dlsym(RTLD_NEXT, "cudaLaunchKernel");
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone; cudaStreamIsCapturing(s, &cs);
    if (cs != cudaStreamCaptureStatusNone) return real(f, g, b, args, sh, s);
    std::lock_guard<std::mutex> lk(mtx);
    if (!want()) return real(f, g, b, args, sh, s);
    const int d = cur_dev(); ensure_ref(d, s);
    R r{d, 0, f, g.x*g.y*g.z}; cudaEventCreate(&r.a); cudaEventCreate(&r.b);
    cudaEventRecord(r.a, s); cudaError_t e = real(f, g, b, args, sh, s); cudaEventRecord(r.b, s);
    recs.push_back(r); if (recs.size() - n_done >= 256) drain_ktl(); return e;
}
extern "C" cudaError_t cudaGraphLaunch(cudaGraphExec_t ge, cudaStream_t s) {
    static auto real = (cudaError_t (*)(cudaGraphExec_t, cudaStream_t)) dlsym(RTLD_NEXT, "cudaGraphLaunch");
    std::lock_guard<std::mutex> lk(mtx);
    if (!want()) return real(ge, s);
    const int d = cur_dev(); ensure_ref(d, s);
    R r{d, 1, (const void *) ge, 0}; cudaEventCreate(&r.a); cudaEventCreate(&r.b);
    cudaEventRecord(r.a, s); cudaError_t e = real(ge, s); cudaEventRecord(r.b, s);
    recs.push_back(r); if (recs.size() - n_done >= 256) drain_ktl(); return e;
}
static void drain_ktl() {
    int cd = cur_dev();
    for (; n_done < recs.size(); n_done++) { R & r = recs[n_done]; cudaSetDevice(r.dev); cudaEventSynchronize(r.b); float a = 0, b = 0; cudaEventElapsedTime(&a, ref[r.dev], r.a); cudaEventElapsedTime(&b, ref[r.dev], r.b); r.ta = ref_host[r.dev] + a; r.tb = ref_host[r.dev] + b; cudaEventDestroy(r.a); cudaEventDestroy(r.b); }
    cudaSetDevice(cd);
}
__attribute__((destructor)) static void fin() {
    if (recs.empty()) return;
    const char * out = getenv("KTL_OUT"); FILE * fp = out ? fopen(out, "w") : stderr;
    for (auto & r : recs) {
        if (r.ta < 0) continue;
        Dl_info di; unsigned long off = 0; if (r.kind == 0 && dladdr(r.f, &di)) off = (unsigned long) r.f - (unsigned long) di.dli_fbase;
        fprintf(fp, "%d %d %.4f %.4f %lx %u\n", r.dev, r.kind, r.ta, r.tb, off, r.grid);
    }
}
