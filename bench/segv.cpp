// LD_PRELOAD: stack of a crash on stderr. g++ -shared -fPIC segv.cpp -o segv.so -ldl
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
#include <stdlib.h>
#include <dlfcn.h>
static void h(int s) { static void * a[400000]; int n = backtrace(a, 400000); (void)!write(2, "\nSEGVTRACE\n", 11); backtrace_symbols_fd(a, n < 6 ? n : 6, 2); (void)!write(2, "...\n", 4); int k = n > 40 ? n - 40 : 0; backtrace_symbols_fd(a + k, n - k, 2); signal(s, SIG_DFL); raise(s); }
extern "C" int pthread_create(pthread_t * t, const pthread_attr_t * at, void * (*f)(void *), void * p) {
    static auto real = (int (*)(pthread_t *, const pthread_attr_t *, void * (*)(void *), void *)) dlsym(RTLD_NEXT, "pthread_create");
    return real(t, at, f, p);
}
__attribute__((constructor)) static void i() {
    void * a[2]; backtrace(a, 2); static char st[1 << 18]; stack_t ss = {}; ss.ss_sp = st; ss.ss_size = sizeof(st); sigaltstack(&ss, nullptr);
    struct sigaction sa = {}; sa.sa_handler = h; sa.sa_flags = SA_ONSTACK; sigaction(SIGSEGV, &sa, nullptr); sigaction(SIGABRT, &sa, nullptr);
}
