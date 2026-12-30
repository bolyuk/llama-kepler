// Do two cells ever get the same row of the KV table? Runs lookup + fill of kepler-kvtier.cu and compares every row of the table with the
// host cell that its tag names. usage: ktrace <rounds> <run length of neighbouring cells> <forget every n rounds> <sets, 15536 = production>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
static constexpr int KT_ROW_K = 272, KT_ROW_VQ4 = 144, KT_WAYS = 4, KT_STAGE = 8704, KT_QUERIES = 4, KT_FILL = 30;
struct kt_state { uint32_t lk_now, fl_now, miss_tot, miss_cur, miss_next; };
//KERNELS
int main(int argc, char ** argv) {
    const int rounds = argc > 1 ? atoi(argv[1]) : 2000, run = argc > 2 ? atoi(argv[2]) : 1, forget = argc > 3 ? atoi(argv[3]) : 20;
    const int n_cell = 409600, n_set = argc > 4 ? atoi(argv[4]) : 15536, rows = n_set*KT_WAYS, nq = 3, per = 1024, stride = per + 1, n = nq*stride;
    uint32_t sh = 0; while ((1ull << (sh + 1)) <= (uint32_t) n_set) { ++sh; }
    uint64_t mm = ((1ull << (32 + sh)) + n_set - 1)/n_set; while (mm >= (1ull << 32)) { --sh; mm = ((1ull << (32 + sh)) + n_set - 1)/n_set; }
    for (int dev = 0; dev < 2; ++dev) {
        CK(cudaSetDevice(dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev));
        char * hk, * hv; CK(cudaHostAlloc(&hk, (size_t) n_cell*KT_ROW_K, 0)); CK(cudaHostAlloc(&hv, (size_t) n_cell*KT_ROW_VQ4, 0));
        for (size_t i = 0; i < (size_t) n_cell*KT_ROW_K/4;   ++i) { ((int *) hk)[i] = (int) (i/(KT_ROW_K/4)); }
        for (size_t i = 0; i < (size_t) n_cell*KT_ROW_VQ4/4; ++i) { ((int *) hv)[i] = (int) (i/(KT_ROW_VQ4/4)); }
        char * tk, * tv; int * tag, * miss, * out, * in; uint32_t * use; unsigned long long * claim; kt_state * st;
        CK(cudaMalloc(&tk, (size_t) (rows + KT_STAGE)*KT_ROW_K)); CK(cudaMalloc(&tv, (size_t) (rows + KT_STAGE)*KT_ROW_VQ4));
        CK(cudaMalloc(&tag, rows*4)); CK(cudaMalloc(&use, rows*4)); CK(cudaMalloc(&claim, n_cell*8)); CK(cudaMalloc(&miss, KT_STAGE*4));
        CK(cudaMalloc(&out, KT_STAGE*4)); CK(cudaMalloc(&in, KT_STAGE*4)); CK(cudaMalloc(&st, sizeof(kt_state)));
        CK(cudaMemset(use, 0, rows*4)); CK(cudaMemset(claim, 0, n_cell*8)); CK(cudaMemset(st, 0, sizeof(kt_state))); CK(cudaMemset(tag, 255, rows*4));
        std::mt19937 rng(7); std::vector<int> l(n), t(rows), o(n); std::vector<char> ck((size_t) (rows + KT_STAGE)*KT_ROW_K), cv((size_t) (rows + KT_STAGE)*KT_ROW_VQ4);
            auto ok = [&](int row, int cell) {
                for (int j = 0; j < KT_ROW_K/4;   ++j) { if (((int *) (ck.data() + (size_t) row*KT_ROW_K))[j]   != cell) { return false; } }
                for (int j = 0; j < KT_ROW_VQ4/4; ++j) { if (((int *) (cv.data() + (size_t) row*KT_ROW_VQ4))[j] != cell) { return false; } }
                return true; };
        char * dp, * dv; int64_t * di; CK(cudaMalloc(&dp, 4*KT_ROW_K)); CK(cudaMalloc(&dv, 4*KT_ROW_VQ4)); CK(cudaMalloc(&di, 32));
        std::vector<char> put(4*KT_ROW_K), putv(4*KT_ROW_VQ4); long wa_in = 0, wa_bad = 0;
        long bad_rows = 0, bad_rounds = 0, bad_read = 0;
        for (int r = 0; r < rounds; ++r) {
            if (r % forget == 0) { CK(cudaMemset(tag, 255, rows*4)); CK(cudaMemset(use, 0, rows*4)); }
            std::vector<int> c(per); // the queries of a round read nearly the same cells
            for (int i = 0; i < per; i += run) { int x = rng() % (n_cell - run); for (int j = 0; j < run && i + j < per; ++j) { c[i + j] = x + j; } }
            std::sort(c.begin(), c.end()); c.erase(std::unique(c.begin(), c.end()), c.end());
            for (int q = 0; q < nq; ++q) { for (size_t i = 0; i < c.size(); ++i) { l[q*stride + i] = c[i]; } l[q*stride + per] = (int) c.size(); }
            if (r % 2) { // new cells of a decode round: 4 in a row, or (after deleted parts) 4 of one set
                int64_t w[4]; const int c0 = rng() % (n_cell - 4*n_set); for (int j = 0; j < 4; ++j) { w[j] = r % 4 == 1 ? c0 + j : c0 + j*n_set; }
                for (int j = 0; j < 4; ++j) { memcpy(put.data() + j*KT_ROW_K, hk + (size_t) w[j]*KT_ROW_K, KT_ROW_K); memcpy(putv.data() + j*KT_ROW_VQ4, hv + (size_t) w[j]*KT_ROW_VQ4, KT_ROW_VQ4); }
                CK(cudaMemcpy(dp, put.data(), 4*KT_ROW_K, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dv, putv.data(), 4*KT_ROW_VQ4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(di, w, 32, cudaMemcpyHostToDevice));
                kt_store_wa<int64_t, KT_ROW_K,   true><<<1, 128>>>(dp, hk, tk, di, 4, tag, use, st, 0, n_set, (uint32_t) mm, sh);
                kt_store_wa<int64_t, KT_ROW_VQ4, true><<<1, 128>>>(dv, hv, tv, di, 4, tag, use, st, 0, n_set, (uint32_t) mm, sh);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(t.data(), tag, rows*4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(ck.data(), tk, ck.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(cv.data(), tv, cv.size(), cudaMemcpyDeviceToHost));
                for (int j = 0; j < 4; ++j) { for (int i = 0; i < KT_WAYS; ++i) { const int q = (int) (w[j] % n_set)*KT_WAYS + i; if (t[q] == w[j]) { ++wa_in; wa_bad += !ok(q, t[q]); } } }
            }
            CK(cudaMemcpy(in, l.data(), n*4, cudaMemcpyHostToDevice));
            kt_lookup<true><<<(n + 255)/256, 256>>>(in, out, tag, use, claim, miss, st, stride, n, 0, n_set, (uint32_t) mm, sh);
            kt_fill<KT_ROW_VQ4, true, true><<<KT_FILL, 256>>>(in, out, tag, use, claim, miss, st, 0, n_set, (uint32_t) mm, sh, hk, hv, tk, tv, rows);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(t.data(), tag, rows*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(o.data(), out, n*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ck.data(), tk, ck.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(cv.data(), tv, cv.size(), cudaMemcpyDeviceToHost));
            int b = 0; for (int i = 0; i < rows; ++i) { b += t[i] >= 0 && !ok(i, t[i]); }
            for (int q = 0; q < nq; ++q) { for (size_t i = 0; i < c.size(); ++i) { bad_read += !ok(o[q*stride + i], c[i]); } }
            bad_rows += b; bad_rounds += b > 0;
        }
        printf("%s: %d rounds, run %d: table rows with the contents of another cell %ld (seen in %ld rounds), wrong rows read by the attention %ld; new cells: %ld in the table, %ld wrong\n", pr.name, rounds, run, bad_rows, bad_rounds, bad_read, wa_in, wa_bad);
    }
}
