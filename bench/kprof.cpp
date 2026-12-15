// LD_PRELOAD kernel profiler: cudaEventRecord around every cudaLaunchKernel, per-kernel GPU time.
// No CUDA graphs (launches inside a capture are passed through untimed). Env KPROF_SKIP = launches to ignore at start.
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <mutex>
#include <algorithm>

typedef cudaError_t (*launch_t)(const void *, dim3, dim3, void **, size_t, cudaStream_t);
struct rec { const void * f; unsigned g; cudaEvent_t a, b; };
static std::vector<rec> pending;
static std::vector<cudaEvent_t> pool;
static std::map<std::pair<const void *, unsigned>, std::pair<long, double>> acc;
static std::mutex mtx;
static long n_launch = 0, skip = -1, seq0 = -1, seqn = 0;
static std::vector<std::pair<const void *, unsigned>> seq;

static cudaEvent_t get_ev() {
    if (!pool.empty()) { cudaEvent_t e = pool.back(); pool.pop_back(); return e; }
    cudaEvent_t e; cudaEventCreate(&e); return e;
}
static void drain() {
    for (auto & r : pending) {
        cudaEventSynchronize(r.b);
        float ms = 0; cudaEventElapsedTime(&ms, r.a, r.b);
        auto & x = acc[{r.f, r.g}]; x.first++; x.second += ms;
        pool.push_back(r.a); pool.push_back(r.b);
    }
    pending.clear();
}

extern "C" cudaError_t cudaLaunchKernel(const void * f, dim3 g, dim3 b, void ** args, size_t sh, cudaStream_t s) {
    static launch_t real = (launch_t) dlsym(RTLD_NEXT, "cudaLaunchKernel");
    if (skip < 0) { const char * e = getenv("KPROF_SKIP"); skip = e ? atol(e) : 0;
        const char * s = getenv("KPROF_SEQ"); if (s) { seq0 = atol(s); const char * c = strchr(s, (int) 44); seqn = c ? atol(c + 1) : 100; } }
    if (seq0 >= 0 && n_launch >= seq0 && n_launch < seq0 + seqn) seq.push_back({f, (unsigned) (g.x*g.y*g.z)});
    std::lock_guard<std::mutex> lk(mtx);
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(s, &cs);
    if (cs != cudaStreamCaptureStatusNone || n_launch++ < skip) return real(f, g, b, args, sh, s);
    cudaEvent_t a = get_ev(), e = get_ev();
    cudaEventRecord(a, s);
    cudaError_t r = real(f, g, b, args, sh, s);
    cudaEventRecord(e, s);
    pending.push_back({f, (unsigned) (g.x*g.y*g.z) * 2048u + b.x, a, e});
    if (pending.size() >= 4096) drain();
    return r;
}

__attribute__((destructor)) static void report() {
    std::lock_guard<std::mutex> lk(mtx);
    drain();
    std::vector<std::pair<double, std::pair<const void *, unsigned>>> v;
    double tot = 0; long cnt = 0;
    for (auto & kv : acc) { v.push_back({kv.second.second, kv.first}); tot += kv.second.second; cnt += kv.second.first; }
    std::sort(v.rbegin(), v.rend());
    const char * out = getenv("KPROF_OUT");
    FILE * fp = out ? fopen(out, "w") : stderr;
    fprintf(fp, "KPROF total %.3f ms, %ld launches\n", tot, cnt);
    for (auto & p : v) {
        Dl_info di; const char * name = "?"; unsigned long off = 0; const char * lib = "?";
        if (dladdr(p.second.first, &di)) { if (di.dli_sname) name = di.dli_sname; off = (unsigned long) p.second.first - (unsigned long) di.dli_fbase; lib = di.dli_fname; }
        fprintf(fp, "%10.3f ms %8ld %8.2f us  %lx %s %s grid=%u blk=%u\n", p.first, acc[p.second].first, 1000*p.first/acc[p.second].first, off, lib, name, p.second.second / 2048u, p.second.second % 2048u);
    }
    for (auto & q : seq) {
        Dl_info di; unsigned long off = 0; const char * lib = "?";
        if (dladdr(q.first, &di)) { off = (unsigned long) q.first - (unsigned long) di.dli_fbase; lib = di.dli_fname; }
        fprintf(fp, "SEQ %lx %s grid=%u\n", off, lib, q.second);
    }
    if (out) fclose(fp);
}
