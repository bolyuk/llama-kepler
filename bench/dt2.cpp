// LD_PRELOAD: wall time per llama_process call per context + state seq get/set (syncs all devices after each llama_process; do NOT use CUDA_LAUNCH_BLOCKING with -sm tensor: the AllReduce kernels deadlock)
#include <dlfcn.h>
#include <chrono>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <cuda_runtime_api.h>
using clk = std::chrono::steady_clock;
struct St { long n = 0; double t = 0; double bytes = 0; };
static std::map<std::string, St> g; static void * prev = nullptr;
static double gap = 0; static long ngap = 0;
static clk::time_point last; static bool have_last = false;
static std::map<void *, char> ids;
static char cid(void * c) { auto it = ids.find(c); if (it != ids.end()) return it->second; char x = 'A' + ids.size(); ids[c] = x; return x; }
static void rec(const std::string & k, clk::time_point t0, double bytes = 0) {
    auto t1 = clk::now(); auto & s = g[k]; s.n++; s.t += std::chrono::duration<double, std::milli>(t1 - t0).count(); s.bytes += bytes;
    last = t1; have_last = true;
}
static void mark_gap(clk::time_point t0) { if (have_last) { gap += std::chrono::duration<double, std::milli>(t0 - last).count(); ngap++; } }
struct llama_batch_ext;
extern "C" int32_t llama_batch_ext_get_n_tokens(const llama_batch_ext *) __attribute__((weak));
extern "C" int llama_process(void * ctx, int type, void * batch) {
    static auto real = (int (*)(void *, int, void *)) dlsym(RTLD_NEXT, "llama_process");
    auto t0 = clk::now(); mark_gap(t0);
    int r = real(ctx, type, batch);
    { int cd = 0, nd = 0; cudaGetDevice(&cd); cudaGetDeviceCount(&nd); for (int d = 0; d < nd; ++d) { cudaSetDevice(d); cudaDeviceSynchronize(); } cudaSetDevice(cd); }
    std::string k = std::string("process ctx ") + cid(ctx) + (prev == ctx ? " after-same" : " after-other");
    prev = ctx; rec(k, t0);
    return r;
}
extern "C" size_t llama_state_seq_get_data_ext(void * ctx, uint8_t * dst, size_t size, int seq, uint32_t flags) {
    static auto real = (size_t (*)(void *, uint8_t *, size_t, int, uint32_t)) dlsym(RTLD_NEXT, "llama_state_seq_get_data_ext");
    auto t0 = clk::now(); mark_gap(t0);
    size_t r = real(ctx, dst, size, seq, flags);
    rec(std::string("state_get ctx ") + cid(ctx), t0, r);
    return r;
}
extern "C" size_t llama_state_seq_set_data_ext(void * ctx, const uint8_t * src, size_t size, int seq, uint32_t flags) {
    static auto real = (size_t (*)(void *, const uint8_t *, size_t, int, uint32_t)) dlsym(RTLD_NEXT, "llama_state_seq_set_data_ext");
    auto t0 = clk::now(); mark_gap(t0);
    size_t r = real(ctx, src, size, seq, flags);
    rec(std::string("state_set ctx ") + cid(ctx), t0, size);
    return r;
}
__attribute__((destructor)) static void fin() {
    for (auto & [k, s] : g) fprintf(stderr, "DT %-28s %5ld calls %8.1f ms %6.2f ms/call %8.2f MB/call\n", k.c_str(), s.n, s.t, s.t / s.n, s.bytes / s.n / 1e6);
    fprintf(stderr, "DT host gaps: %ld, %.1f ms, %.2f ms/gap\n", ngap, gap, ngap ? gap / ngap : 0);
}
