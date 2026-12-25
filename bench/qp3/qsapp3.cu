// sparse attention of prompt batches: production against loading the next cells ahead. usage: qsapp3 [queries] [cells]
#include "prod.cuh"
#include "pre.cuh"
#include "pa.cuh"
#include "pb.cuh"
#include "pc.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
typedef void (*kfn)(const char *, const char *, const char *, const int *, float *, float, int, int, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
int main(int c, char ** a) {
    const int nq = c > 1 ? atoi(a[1]) : 1024, n = c > 2 ? atoi(a[2]) : 2051, cells = 8192, D = 256, NH = 8, RB = 272;
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); printf("== %s, %d queries, %d cells\n", p.name, nq, n);
    std::mt19937 rng(5); std::normal_distribution<float> nd(0, 1);
    std::vector<uint8_t> k((size_t) cells*RB), v(k.size());
    for (auto * m : {&k, &v}) for (size_t o = 0; o < m->size(); o += 34) { const float d = 0.02f; __half h = __float2half(d); memcpy(&(*m)[o], &h, 2); for (int i = 0; i < 32; ++i) (*m)[o + 2 + i] = (uint8_t) (int8_t) std::max(-127.0f, std::min(127.0f, nd(rng)*40)); }
    std::vector<float> q((size_t) nq*NH*D); for (auto & x : q) x = nd(rng);
    const int cap = n + 13; std::vector<int> rows((size_t) nq*(cap + 1)); std::vector<int> all(cells); for (int i = 0; i < cells; ++i) all[i] = i;
    for (int t = 0; t < nq; ++t) { for (int i = 0; i < n; ++i) std::swap(all[i], all[i + rng() % (cells - i)]); std::vector<int> s(all.begin(), all.begin() + n); std::sort(s.begin(), s.end()); std::copy(s.begin(), s.end(), rows.begin() + (size_t) t*(cap + 1)); rows[(size_t) t*(cap + 1) + cap] = n - t % 7; }
    char * dk, * dv; float * dq, * dd; int * dr;
    CK(cudaMalloc(&dk, k.size())); CK(cudaMalloc(&dv, v.size())); CK(cudaMalloc(&dq, q.size()*4)); CK(cudaMalloc(&dd, q.size()*4)); CK(cudaMalloc(&dr, rows.size()*4));
    CK(cudaMemcpy(dk, k.data(), k.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dv, v.data(), v.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dq, q.data(), q.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dr, rows.data(), rows.size()*4, cudaMemcpyHostToDevice));
    kfn f[] = {kepler_qsa_pp_q8_0, qsa_pre, qsa_a, qsa_b, qsa_c}; const char * nm[] = {"production", "next cells ahead", "  a", "  b", "  c"};
    std::vector<float> o0(q.size()), o(q.size());
    for (int i = 0; i < 5; ++i) { float best = 1e9; cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); CK(cudaMemset(dd, 0, q.size()*4));
        for (int r = 0; r < 5; ++r) { cudaEventRecord(e0); f[i]<<<nq, 64>>>((char *) dq, dk, dv, dr, dd, 0.05f, cap, 1, D*4, NH*D*4, RB, 0, RB, 0); CK(cudaGetLastError()); cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms, e0, e1); best = std::min(best, ms); }
        CK(cudaMemcpy(o.data(), dd, o.size()*4, cudaMemcpyDeviceToHost)); if (!i) o0 = o; double e = 0, s = 0; for (size_t j = 0; j < o.size(); ++j) { e += pow(o[j] - o0[j], 2); s += pow(o0[j], 2); }
        printf("  %-20s %8.3f ms, rel. difference %.1e\n", nm[i], best, sqrt(e/s)); }
}
