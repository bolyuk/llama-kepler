// kprof3 = kprof2 + launch gate: before each timed kernel a spin kernel waits on a host-mapped counter that the host
// bumps only after the kernel and its end event are queued, so the events bracket pure kernel time (no launch-latency
// idle). Build: nvcc -c kgate.cu; g++ -shared kprof3.cpp kgate.o -lcudart.
// Never blocks the host while kernels are queued: a deferred AllReduce (0046) spins until the peer card's half is launched,
// so waiting for an event before that deadlocks. Finished events are polled; the blocking drain runs only at exit.
// LD_PRELOAD kernel profiler: cudaEventRecord around every cudaLaunchKernel, per-kernel GPU time.
// No CUDA graphs (launches inside a capture are passed through untimed). Env KPROF_SKIP = launches to ignore at start, KPROF_TRIG = file that switches timing on.
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <mutex>
#include <algorithm>

typedef cudaError_t (*launch_t)(const void *, dim3, dim3, void **, size_t, cudaStream_t);
struct rec { const void * f; unsigned g; cudaEvent_t a, b; int dev; int tag; };
static int g_tag = 0, g_tag_ctx = 0; static void * g_ctx0 = nullptr;
extern "C" int llama_process(void * ctx, int type, void * batch) {
    static auto real = (int (*)(void *, int, void *)) dlsym(RTLD_NEXT, "llama_process");
    if (!g_ctx0) g_ctx0 = ctx; g_tag = ctx == g_ctx0 ? 0 : 1; g_tag_ctx = g_tag; return real(ctx, type, batch); }
static std::vector<rec> pending;
static std::map<int, std::vector<cudaEvent_t>> pools; static double dev_ms[8]; static long dev_n[8];
static std::map<std::pair<const void *, unsigned long>, std::pair<long, double>> acc;
static std::mutex mtx;
static long n_launch = 0, skip = -1, seq0 = -1, seqn = 0;
static std::vector<std::pair<const void *, unsigned>> seq;

static int cur_dev() { int d = 0; cudaGetDevice(&d); return d; }
static cudaEvent_t get_ev(int d) {
    auto & pool = pools[d];
    if (pool.empty()) for (int i = 0; i < 1024; i++) { cudaEvent_t e; cudaEventCreate(&e); pool.push_back(e); }
    cudaEvent_t e = pool.back(); pool.pop_back(); return e;
}
static void drain(bool block) {
    size_t keep = 0;
    for (auto & r : pending) {
        if (block) cudaEventSynchronize(r.b); else if (cudaEventQuery(r.b) != cudaSuccess) { pending[keep++] = r; continue; }
        float ms = 0; cudaEventElapsedTime(&ms, r.a, r.b);
        auto & x = acc[{r.f, (unsigned long) r.g + ((unsigned long) r.tag << 40)}]; x.first++; x.second += ms; dev_ms[r.dev & 7] += ms; dev_n[r.dev & 7]++;
        pools[r.dev].push_back(r.a); pools[r.dev].push_back(r.b);
    }
    pending.resize(keep);
}

extern "C" const void * kp_gate_fn();
static unsigned * g_cnt[8]; static unsigned g_val[8];
static unsigned * gate_ctr(int d) {
    if (!g_cnt[d]) { void * p = nullptr; cudaHostAlloc(&p, 64, cudaHostAllocMapped | cudaHostAllocPortable); *(volatile unsigned *) p = 0; g_cnt[d] = (unsigned *) p; }
    return g_cnt[d]; }
extern "C" cudaError_t cudaLaunchKernel(const void * f, dim3 g, dim3 b, void ** args, size_t sh, cudaStream_t s) {
    static launch_t real = (launch_t) dlsym(RTLD_NEXT, "cudaLaunchKernel");
    if (skip < 0) { const char * e = getenv("KPROF_SKIP"); skip = e ? atol(e) : 0;
        const char * s = getenv("KPROF_SEQ"); if (s) { seq0 = atol(s); const char * c = strchr(s, (int) 44); seqn = c ? atol(c + 1) : 100; } }
    if (seq0 >= 0 && n_launch >= seq0 && n_launch < seq0 + seqn) seq.push_back({f, (unsigned) (g.x*g.y*g.z)});
    std::lock_guard<std::mutex> lk(mtx);
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(s, &cs);
    // KPROF_TRIG = file: only time launches while it exists (looked up every 16 launches)
    static const char * trig = getenv("KPROF_TRIG"); static bool live = !trig; static unsigned look = 0;
    if (trig && look++ % 16 == 0) live = access(trig, F_OK) == 0;
    if (cs != cudaStreamCaptureStatusNone || n_launch++ < skip || !live) return real(f, g, b, args, sh, s);
    const int dv = cur_dev();
    cudaEvent_t a = get_ev(dv), e = get_ev(dv);
    unsigned * ctr = gate_ctr(dv); const unsigned v = ++g_val[dv];
    { static const void * gf = kp_gate_fn(); unsigned * cp = ctr; unsigned vv = v; void * ga[2] = { &cp, &vv }; real(gf, dim3(1), dim3(1), ga, 0, s); }
    cudaEventRecord(a, s);
    cudaError_t r = real(f, g, b, args, sh, s);
    cudaEventRecord(e, s);
    __sync_synchronize(); *(volatile unsigned *) ctr = v;
    pending.push_back({f, (unsigned) (g.x*g.y*g.z) * 2048u + b.x, a, e, dv, g_tag_ctx*2 + dv});
    static size_t next = 256; if (pending.size() >= next) { drain(false); next = pending.size() + 256; }
    return r;
}

// CUDA graphs: GPU time of each cudaGraphLaunch (events around it) + wall time between the first and last launch
#include <chrono>
typedef cudaError_t (*glaunch_t)(cudaGraphExec_t, cudaStream_t);
struct grec { cudaEvent_t a, b; int dev; }; static double gdev_ms[8]; static long gdev_n[8];
static std::vector<grec> gpending;
static long g_n = 0; static double g_ms = 0, g_min = 1e9, g_max = 0;
static std::chrono::steady_clock::time_point g_t0, g_t1;
static void gdrain(bool block) {
    size_t keep = 0;
    for (auto & r : gpending) { if (block) cudaEventSynchronize(r.b); else if (cudaEventQuery(r.b) != cudaSuccess) { gpending[keep++] = r; continue; } float ms = 0; cudaEventElapsedTime(&ms, r.a, r.b);
        g_ms += ms; g_min = std::min(g_min, (double) ms); g_max = std::max(g_max, (double) ms); gdev_ms[r.dev & 7] += ms; gdev_n[r.dev & 7]++; pools[r.dev].push_back(r.a); pools[r.dev].push_back(r.b); }
    gpending.resize(keep);
}
extern "C" cudaError_t cudaGraphLaunch(cudaGraphExec_t ge, cudaStream_t s) {
    static glaunch_t real = (glaunch_t) dlsym(RTLD_NEXT, "cudaGraphLaunch");
    std::lock_guard<std::mutex> lk(mtx);
    if (skip < 0) { const char * e = getenv("KPROF_SKIP"); skip = e ? atol(e) : 0; }
    static long seen = 0; const char * gs = getenv("KPROF_GSKIP"); static long gskip = gs ? atol(gs) : 20;
    if (seen++ < gskip) return real(ge, s);
    auto now = std::chrono::steady_clock::now(); if (g_n == 0) g_t0 = now; g_t1 = now;
    const int dv = cur_dev();
    cudaEvent_t a = get_ev(dv), e = get_ev(dv);
    cudaEventRecord(a, s); cudaError_t r = real(ge, s); cudaEventRecord(e, s);
    gpending.push_back({a, e, dv}); g_n++;
    if (gpending.size() >= 16) gdrain(false);
    return r;
}

// host-side wall time and count of selected CUDA runtime calls (after the first graph launch)
struct hstat { long n = 0; double ms = 0; long bytes = 0; };
static std::map<std::string, hstat> hst;
#define HWRAP_BEGIN auto _t0 = std::chrono::steady_clock::now();
#define HWRAP_END(name, b) if (g_n > 0) { auto & h = hst[name]; h.n++; h.bytes += (b); h.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t0).count(); }
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    static auto real = (cudaError_t (*)(cudaStream_t)) dlsym(RTLD_NEXT, "cudaStreamSynchronize");
    HWRAP_BEGIN cudaError_t r = real(s); HWRAP_END("cudaStreamSynchronize", 0) return r; }
extern "C" cudaError_t cudaMemcpyAsync(void * d, const void * src, size_t n, cudaMemcpyKind k, cudaStream_t s) {
    static auto real = (cudaError_t (*)(void *, const void *, size_t, cudaMemcpyKind, cudaStream_t)) dlsym(RTLD_NEXT, "cudaMemcpyAsync");
    HWRAP_BEGIN cudaError_t r = real(d, src, n, k, s);
    HWRAP_END(k == cudaMemcpyHostToDevice ? "cudaMemcpyAsync H2D" : k == cudaMemcpyDeviceToHost ? "cudaMemcpyAsync D2H" : "cudaMemcpyAsync other", n) return r; }
extern "C" cudaError_t cudaMemcpy(void * d, const void * src, size_t n, cudaMemcpyKind k) {
    static auto real = (cudaError_t (*)(void *, const void *, size_t, cudaMemcpyKind)) dlsym(RTLD_NEXT, "cudaMemcpy");
    HWRAP_BEGIN cudaError_t r = real(d, src, n, k);
    HWRAP_END(k == cudaMemcpyHostToDevice ? "cudaMemcpy H2D" : k == cudaMemcpyDeviceToHost ? "cudaMemcpy D2H" : "cudaMemcpy other", n) return r; }
extern "C" cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    static auto real = (cudaError_t (*)(cudaEvent_t)) dlsym(RTLD_NEXT, "cudaEventSynchronize");
    return real(e); }
extern "C" cudaError_t cudaDeviceSynchronize() {
    static auto real = (cudaError_t (*)()) dlsym(RTLD_NEXT, "cudaDeviceSynchronize");
    HWRAP_BEGIN cudaError_t r = real(); HWRAP_END("cudaDeviceSynchronize", 0) return r; }

__attribute__((destructor)) static void report() {
    std::lock_guard<std::mutex> lk(mtx);
    drain(true); gdrain(true);
    std::vector<std::pair<double, std::pair<const void *, unsigned long>>> v;
    double tot = 0; long cnt = 0;
    for (auto & kv : acc) { v.push_back({kv.second.second, kv.first}); tot += kv.second.second; cnt += kv.second.first; }
    std::sort(v.rbegin(), v.rend());
    const char * out = getenv("KPROF_OUT");
    if (cnt == 0 && g_n == 0) return; // e.g. a parent process that only forked workers
    FILE * fp = out ? fopen(out, "w") : stderr;
    fprintf(fp, "KPROF total %.3f ms, %ld launches\n", tot, cnt);
    if (g_n > 1) fprintf(fp, "GRAPHS %ld launches, GPU %.3f ms (avg %.1f us, min %.1f, max %.1f), wall first->last launch %.3f ms\n",
        g_n, g_ms, 1000*g_ms/g_n, 1000*g_min, 1000*g_max, std::chrono::duration<double, std::milli>(g_t1 - g_t0).count());
    for (int d = 0; d < 8; d++) { if (dev_n[d]) fprintf(fp, "DEV %d kernels n=%ld %.3f ms\n", d, dev_n[d], dev_ms[d]); if (gdev_n[d]) fprintf(fp, "DEV %d graphs n=%ld %.3f ms\n", d, gdev_n[d], gdev_ms[d]); }
    for (auto & kv : hst) fprintf(fp, "HOST %-24s n=%7ld  %9.3f ms  avg %7.1f us  %10ld bytes\n", kv.first.c_str(), kv.second.n, kv.second.ms, 1000*kv.second.ms/kv.second.n, kv.second.bytes);
    for (auto & p : v) {
        Dl_info di; const char * name = "?"; unsigned long off = 0; const char * lib = "?";
        if (dladdr(p.second.first, &di)) { if (di.dli_sname) name = di.dli_sname; off = (unsigned long) p.second.first - (unsigned long) di.dli_fbase; lib = di.dli_fname; }
        fprintf(fp, "%10.3f ms %8ld %8.2f us  %lx %s %s ctx=%lu grid=%u blk=%u\n", p.first, acc[p.second].first, 1000*p.first/acc[p.second].first, off, lib, name, p.second.second >> 40, (unsigned) (p.second.second & 0xffffffffffUL) / 2048u, (unsigned) (p.second.second % 2048u));
    }
    for (auto & q : seq) {
        Dl_info di; unsigned long off = 0; const char * lib = "?";
        if (dladdr(q.first, &di)) { off = (unsigned long) q.first - (unsigned long) di.dli_fbase; lib = di.dli_fname; }
        fprintf(fp, "SEQ %lx %s grid=%u\n", off, lib, q.second);
    }
    if (out) fclose(fp);
}
