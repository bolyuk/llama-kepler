// hc_down [8192 x 260] in the conditions of the decode graph: x freshly written by the kernel before, tensors at any 128-byte
// offset, x at changing addresses. Question: why does the server need 27 us for a launch setting that takes 19.5 us in bench/dense2.cu?
// Build like bench/hcpre.cu
#include "cold.cuh"
static constexpr int NT = 32, NX = 8;
static __global__ void empty(int * p) { if (p) *p = 0; }
static char * W; static float * X, * XS, * Y, * S;
int main() {
    const size_t gap = (size_t) 4 << 20; srand(1); cold_init();
    std::vector<uint16_t> h(NT*gap/2); for (auto & v : h) v = (uint16_t) (0x1000 + rand() % 0x2000);
    CK(cudaMalloc(&W, NT*gap + 4096)); CK(cudaMemcpy(W, h.data(), NT*gap, cudaMemcpyHostToDevice));
    const int xs = 2*8192; std::vector<float> x(xs*(NX + 1)); for (auto & v : x) v = rand()/(float) RAND_MAX*2 - 1;
    CK(cudaMalloc(&X, x.size()*4 + 4096)); CK(cudaMemcpy(X, x.data(), x.size()*4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&XS, x.size()*4)); CK(cudaMemcpy(XS, x.data(), x.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&Y, 1 << 16)); CK(cudaMalloc(&S, 1 << 16));
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("%s\n", p.name);
    auto mk = [&](int i, size_t wo, size_t xo, int nx) { kg_args a = {}; a.W = W + (size_t) ((i*37) % NT)*gap + wo; a.x = (const float *) ((char *) (X + (size_t) (i % nx)*xs) + xo); a.y = Y; a.nb = 256; a.row_stride = 8704; a.nrows = 260;
        a.s_x_tok = 8192; a.s_y_tok = 260; a.fused_out = true; a.out_scale = 0.5f; a.y_silu = S; a.n_silu = 256; a.s_silu_tok = 256; return a; };
    auto old_ = [&](const kg_args & a) { kepler_gemv_q8r_t2<16, 4, 2, 2, 2, false, false, true><<<30, 512>>>(a); };
    auto new_ = [&](const kg_args & a) { kepler_gemv_q8r_t2<16, 6, 3, 1, 2, true, false, true><<<15, 512>>>(a); };
    printf("  empty kernel: warm %.2f us, cold %.2f us; filler %.1f us\n", cold_tm([&](int) { empty<<<1, 1>>>(nullptr); }), cold_time([&](int) { empty<<<1, 1>>>(nullptr); }), cold_t0);
#define V(R, RB, M, PF, G) { auto f = [&](int i) { kepler_gemv_q8r_t2<16, R, RB, M, 2, PF, false, true><<<G, 512>>>(mk(i, 0, 0, 1)); }; \
    printf("  hc_down R" #R " RB" #RB " M" #M " pf" #PF " grid" #G "  warm %6.2f  cold %6.2f us\n", cold_tm(f), cold_time(f)); }
    V(4, 2, 2, false, 30) V(4, 2, 2, false, 60) V(6, 3, 1, true, 15) V(6, 6, 1, true, 15) V(4, 1, 1, true, 15) V(2, 2, 2, false, 30) V(2, 1, 2, false, 30) V(3, 3, 1, true, 15) V(4, 1, 2, false, 30) V(1, 1, 2, false, 30)
    V(1, 1, 1, true, 15) V(2, 2, 1, true, 15) V(2, 1, 1, true, 15) V(3, 1, 1, true, 15) V(3, 3, 2, false, 30) V(5, 5, 1, true, 15)
}
