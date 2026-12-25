// LD_PRELOAD: wall time of llama_process per context and batch size. The cards are waited for before and after each call, so the
// time of a call is its own. host = until the call returns, all = until the cards are done.
// g++ -O2 -shared -fPIC lptime.cpp -o lptime.so -ldl
#include <chrono>
#include <cstdio>
#include <dlfcn.h>
#include <map>
#include <tuple>
static std::map<std::tuple<int, int>, std::tuple<long, double, double>> acc;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
extern "C" void llama_synchronize(void * ctx);
static void * c0 = nullptr, * c1 = nullptr;
extern "C" int llama_process(void * ctx, int type, void * batch) {
    static auto real = (int (*)(void *, int, void *)) dlsym(RTLD_NEXT, "llama_process");
    static auto sync = (void (*)(void *)) dlsym(RTLD_DEFAULT, "llama_synchronize");
    if (!c0) c0 = ctx; else if (ctx != c0) c1 = ctx;
    sync(c0); if (c1) sync(c1);
    const double a = now(); const int r = real(ctx, type, batch); const double b = now(); sync(ctx); const double c = now();
    auto & x = acc[{ctx == c0 ? 0 : 1, c - a > 40 ? 1 : 0}];
    std::get<0>(x)++; std::get<1>(x) += b - a; std::get<2>(x) += c - a;
    return r;
}
__attribute__((destructor)) static void rep() {
    for (auto & kv : acc) fprintf(stderr, "LPTIME ctx %d big %d calls %ld host %.1f ms all %.1f ms\n", std::get<0>(kv.first), std::get<1>(kv.first), std::get<0>(kv.second), std::get<1>(kv.second), std::get<2>(kv.second));
}
