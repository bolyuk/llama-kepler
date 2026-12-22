// Launch settings of kepler_gemv_q8r_t2 for the shexp GLU [2048 x 256] x2 and hc_down [8192 x 260] (scale + silu), 2-3 tokens.
// Question: which of them wait for reads instead of moving bytes (floor at ~200 GB/s: 5.6 us and 11.3 us)?
// Build like bench/hcpre.cu. Run: CUDA_VISIBLE_DEVICES=<d> ./dense2
#include "kepler-gemv.cu"
#include <vector>
#include <cstdio>
#include <chrono>
#include <cmath>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static constexpr int NT = 8;
static char * W[NT]; static float * X, * Y, * S; static std::vector<float> ref; static int nsm = 15;
template <typename F> static void run(const char * nm, int nc, int K, int rows, bool glu, bool isref, F f) {
    kg_args a = {}; a.x = X; a.y = Y; a.nb = K/32; a.row_stride = K/32*34; a.nrows = rows; a.s_x_tok = K; a.s_y_tok = rows;
    if (!glu) { a.fused_out = true; a.out_scale = 0.5f; a.y_silu = S; a.n_silu = 256; a.s_silu_tok = 256; }
    std::vector<float> o(rows*nc);
    double best = 1e9;
    for (int r = -1; r < 7; ++r) {
        CK(cudaDeviceSynchronize()); auto t0 = std::chrono::steady_clock::now();
        const int n = r < 0 ? 1 : 400;
        for (int i = 0; i < n; ++i) { a.W = W[i % NT]; a.W2 = W[i % NT] + (size_t) rows*a.row_stride; f(a); }
        CK(cudaDeviceSynchronize());
        if (r < 0) { CK(cudaMemcpy(o.data(), Y, o.size()*4, cudaMemcpyDeviceToHost)); continue; }
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/n);
    }
    if (isref) ref = o;
    double md = 0, mr = 0; for (size_t i = 0; i < o.size(); ++i) { md = std::max(md, (double) fabsf(o[i] - ref[i])); mr = std::max(mr, (double) fabsf(ref[i])); }
    printf("  NC%d %-34s %6.2f us  reldiff %.0e\n", nc, nm, best, md/mr);
}
#define G(NW, R, RB, M, PF) run("GLU NW" #NW " R" #R " RB" #RB " M" #M " pf" #PF, NC, 2048, 256, true, first, [&](const kg_args & a) { \
    kepler_gemv_q8r_t2<NW, R, RB, M, NC, PF, true, false><<<std::min((256 + R - 1)/R, nsm*M), NW*32>>>(a); }); first = false;
#define H(R, RB, M, PF, OCC) run("hc_down R" #R " RB" #RB " M" #M " pf" #PF " x" #OCC, NC, 8192, 260, false, first, [&](const kg_args & a) { \
    kepler_gemv_q8r_t2<16, R, RB, M, NC, PF, false, true><<<std::min((260 + R - 1)/R, nsm*M*OCC), 512>>>(a); }); first = false;
template <int NC> static void all() {
    bool first = true;
    if constexpr (NC == 2) { G(4, 4, 2, 6, false) } else { G(4, 4, 2, 4, true) }
    G(4, 4, 4, 4, false) G(4, 4, 4, 6, false) G(4, 4, 8, 4, false) G(4, 2, 2, 8, false) G(4, 2, 4, 8, false) G(4, 2, 4, 6, false) G(4, 2, 2, 8, true) G(4, 4, 2, 6, true) G(4, 4, 4, 4, true)
    G(4, 1, 2, 8, false) G(4, 1, 2, 16, false)
    first = true;
    if constexpr (NC == 2) { H(4, 2, 2, false, 1) H(4, 2, 2, false, 2) } else { H(4, 2, 1, true, 1) H(4, 2, 1, true, 2) }
    H(4, 4, 2, false, 1) H(4, 4, 2, false, 2) H(4, 2, 2, true, 1) H(4, 2, 2, true, 2) H(8, 2, 2, false, 1) H(8, 4, 2, false, 1) H(8, 4, 2, false, 2) H(8, 4, 1, true, 1) H(8, 4, 1, true, 2) H(2, 2, 2, false, 1) H(2, 2, 2, false, 2)
    H(4, 4, 1, true, 1) H(4, 4, 1, true, 2) H(8, 8, 1, false, 1) H(8, 8, 1, false, 2)
}
int main() {
    const size_t sz = 2400000; std::vector<char> h(sz); srand(1);
    // both shapes start a row with the 16-bit scales; one buffer serves both, so keep every 16-bit word a small positive half
    for (int t = 0; t < NT; ++t) {
        for (size_t i = 0; i < sz; i += 2) *(uint16_t *) &h[i] = (uint16_t) (0x1000 + rand() % 0x2000);
        CK(cudaMalloc(&W[t], sz)); CK(cudaMemcpy(W[t], h.data(), sz, cudaMemcpyHostToDevice));
    }
    std::vector<float> x(4*8192); for (auto & v : x) v = rand()/(float) RAND_MAX*2 - 1;
    CK(cudaMalloc(&X, x.size()*4)); CK(cudaMemcpy(X, x.data(), x.size()*4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&Y, 1 << 16)); CK(cudaMalloc(&S, 1 << 16));
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("%s\n", p.name);
    all<2>(); all<3>();
}
