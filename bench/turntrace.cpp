// LD_PRELOAD: timeline of a chat turn. One line per call of llama_process / state save / state load / seq_rm / sampling wait, with the gap since
// the end of the previous call. TT_SYNC=1 waits for the cards around every call (time per call is its own), 0 only logs.
// g++ -std=c++17 -O2 -shared -fPIC -I include -I ggml/include -I src turntrace.cpp -o turntrace.so -ldl ; TT_OUT=<file>
#include "llama.h"
#include "llama-batch.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static FILE * out() { static FILE * f = fopen(getenv("TT_OUT") ? getenv("TT_OUT") : "/tmp/turntrace.txt", "w"); return f; }
static bool dosync() { static bool s = getenv("TT_SYNC") && atoi(getenv("TT_SYNC")); return s; }
static llama_context * c0 = nullptr, * c1 = nullptr;
static double last = 0, t0 = now();
static void see(llama_context * c) { if (!c0) c0 = c; else if (c != c0) c1 = c; }
static void sync() { static auto s = (void (*)(llama_context *)) dlsym(RTLD_NEXT, "llama_synchronize"); if (dosync()) { if (c0) s(c0); if (c1) s(c1); } }
static void log(const char * what, llama_context * c, long n, double a, double b, double e) {
    fprintf(out(), "%10.1f gap %7.2f %-9s ctx %d n %8ld host %7.2f all %7.2f\n", a - t0, last ? a - last : 0, what, c == c0 ? 0 : 1, n, b - a, e - a); last = e; fflush(out());
}
#define REAL(f) static auto real = (decltype(&f)) dlsym(RTLD_NEXT, #f)
extern "C" int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    REAL(llama_process); see(ctx); sync();
    const double a = now(); const auto r = real(ctx, type, batch); const double b = now(); sync(); log("process", ctx, batch->tokens.size(), a, b, now()); return r;
}
extern "C" size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id s, llama_state_seq_flags fl) {
    REAL(llama_state_seq_get_data_ext); see(ctx); sync();
    const double a = now(); const auto r = real(ctx, dst, size, s, fl); const double b = now(); log(fl & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE ? "save-dev" : "save", ctx, r, a, b, b); return r;
}
extern "C" size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id s, llama_state_seq_flags fl) {
    REAL(llama_state_seq_set_data_ext); see(ctx); sync();
    const double a = now(); const auto r = real(ctx, src, size, s, fl); const double b = now(); sync(); log(fl & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE ? "load-dev" : "load", ctx, r, a, b, now()); return r;
}
extern "C" void llama_synchronize(llama_context * ctx) {
    REAL(llama_synchronize); const double a = now(); real(ctx); const double b = now(); if (b - a > 1) log("wait", ctx, 0, a, b, b);
}
