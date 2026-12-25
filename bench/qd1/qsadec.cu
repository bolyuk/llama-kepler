// sparse attention of 1-4 queries (decode), split over blocks. usage: qsadec [cells]
#include "dec.cuh"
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
    const int nq = 4, n = c > 1 ? atoi(a[1]) : 2051, cells = 98304, D = 256, NH = 8, RB = 272;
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
    float * part; float2 * meta; CK(cudaMalloc(&part, (size_t) 4*8*240*D*4)); CK(cudaMalloc(&meta, 4*8*240*8));
    std::vector<float> o0(q.size()), o(q.size());
    int nsm; { cudaDeviceProp pp; cudaGetDeviceProperties(&pp, 0); nsm = pp.multiProcessorCount; }
    kepler_qsa_pp_q8_0<<<nq, 64>>>((char *) dq, dk, dv, dr, dd, 0.05f, cap, 1, D*4, NH*D*4, RB, 0, RB, 0); CK(cudaGetLastError());
    CK(cudaMemcpy(o0.data(), dd, o0.size()*4, cudaMemcpyDeviceToHost));
    for (int t : {1, 2, 3, 4}) for (int per : {4, 6, 8, 12, 16}) {
        const int ns = std::max(nsm*per/t, (n + 63 + 4)/60);
        if (ns > 240) continue;
        CK(cudaMemset(dd, 0, o.size()*4));
        auto k1 = [&] { kepler_qsa_dec_q8_0<8><<<t*ns, 64>>>((char *) dq, dk, dv, dr, part, meta, 0.05f, cap, 1, ns, D*4, NH*D*4, RB, 0, 0); };
        auto k2 = [&] { kepler_qsa_dec_sum<<<t*NH, 64>>>(part, meta, dd, ns); };
        auto tm = [&](auto f) { cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float best = 1e9, ms;
            for (int r = 0; r < 5; ++r) { cudaEventRecord(e0); for (int i = 0; i < 50; ++i) f(); cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError()); cudaEventElapsedTime(&ms, e0, e1); best = std::min(best, ms); } return best*20; };
        const float a1 = tm(k1), a2 = tm(k2), a3 = tm([&] { k1(); k2(); });
        CK(cudaMemcpy(o.data(), dd, o.size()*4, cudaMemcpyDeviceToHost)); double e = 0, s = 0; for (size_t j = 0; j < (size_t) t*NH*D; ++j) { e += pow(o[j] - o0[j], 2); s += pow(o0[j], 2); }
        printf("  %d queries, %3d splits (%2d blocks/SM, %4.1f cells): attention %6.1f us, sum %5.1f us, both %6.1f us, rel. difference %.1e\n", t, ns, per, (float) n/ns, a1, a2, a3, sqrt(e/s)); }
}
