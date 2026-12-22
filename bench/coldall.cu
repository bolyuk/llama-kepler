// Hot kernels of the decode graph, launch settings and compact variants, with warm and cold instruction caches (bench/cold.cuh).
// Build like bench/hcpre.cu
#include "cold.cuh"
static constexpr int NT = 32; static char * W; static float * X, * Y, * E, * SM; static int32_t * ID; static unsigned * CNT;
static const size_t gap = (size_t) 4 << 20;
static kg_args mk(int i, int K, int rows, bool glu = false) {
    kg_args a = {}; a.nb = K/32; a.row_stride = K/32*34; a.W = W + (size_t) ((i*7) % NT)*gap; a.W2 = a.W + (size_t) rows*a.row_stride; a.x = X; a.y = Y; a.nrows = rows; a.s_x_tok = K; a.s_y_tok = rows; return a;
}
template <typename F> static void rep(const char * n, F f) { printf("  %-46s warm %6.2f  cold %6.2f us\n", n, cold_tm(f), cold_time(f)); fflush(stdout); }
#define T2(NAME, K, ROWS, NW, R, RB, M, NC, PF, GLU, FUSED, GATE, G) rep(NAME " NW" #NW " R" #R " RB" #RB " M" #M " pf" #PF " grid" #G, [&](int i) { \
    kg_args a = mk(i, K, ROWS); if (FUSED) { a.fused_out = true; a.out_scale = 0.5f; a.y_silu = Y + 8192; a.n_silu = 256; a.s_silu_tok = 256; } \
    kepler_gemv_q8r_t2<NW, R, RB, M, NC, PF, GLU, FUSED, GATE><<<std::min((ROWS + R - 1)/R, G), NW*32>>>(a); });
#define NAR(ROWS, R, M, NC, TE, UR) rep("narrow R" #R " M" #M " te" #TE " ur" #UR " rows" #ROWS, [&](int i) { kg_args a = mk(i, 256, ROWS); \
    if (TE) { a.t_experts = E; a.t_weights = SM; a.t_g = SM + 64; a.t_dst = Y + 16384; a.t_ne = 8; a.t_sd = ROWS; } kepler_gemv_q8r_narrow_t2<8, 4, R, M, NC, TE, UR><<<(ROWS + 8*R - 1)/(8*R), 128>>>(a); });
#define RA (const uint4 *) (W + (size_t) ((i*7) % NT)*gap), (const float4 *) X, 512, Y, SM + 128, ID, 1.0f, CNT, (const float4 *) (X + 65536), SM + 256
template <int NC> static void all() {
    printf(" %d tokens\n", NC);
    rep("router old", [&](int i) { kepler_router_f16_topk8_kernel<NC, 8, 1><<<32, 256>>>(RA); });
    rep("router xreg unrolled", [&](int i) { kepler_router_f16_topk8_xreg_kernel<NC, 8><<<65, 256>>>(RA); });
    rep("router xreg loop", [&](int i) { kepler_router_f16_topk8_xreg_kernel<NC, 1><<<65, 256>>>(RA); });
    rep("hc_pre old", [&](int i) { kepler_gemv_q8r_hc_pre<8, 4, 8, NC><<<512, 128>>>(mk(i, 256, 8192), X, Y, 2048, 2048, 8192, 2048, 0.5f); });
    rep("hc_pre t2 M6", [&](int i) { kepler_gemv_q8r_hc_pre_t2<4, 6, NC><<<512, 128>>>(mk(i, 256, 8192), X, Y, 2048, 2048, 8192, 2048, 0.5f); });
    rep("hc_pre t2 M8", [&](int i) { kepler_gemv_q8r_hc_pre_t2<4, 8, NC><<<512, 128>>>(mk(i, 256, 8192), X, Y, 2048, 2048, 8192, 2048, 0.5f); });
    NAR(2048, 2, 6, NC, 0, 2) NAR(2048, 2, 6, NC, 8, 2) NAR(2048, 2, 6, NC, 8, 1) NAR(2048, 2, 4, NC, 8, 2) NAR(2048, 4, 4, NC, 8, 4) NAR(2048, 4, 4, NC, 8, 1) NAR(2048, 4, 6, NC, 8, 1) NAR(2048, 1, 8, NC, 8, 1) NAR(2048, 1, 6, NC, 8, 1)
    if constexpr (NC == 2) { T2("GLU prod", 2048, 256, 4, 4, 2, 6, NC, false, true, false, true, 64) } else { T2("GLU prod", 2048, 256, 4, 4, 2, 4, NC, true, true, false, true, 64) }
    T2("GLU", 2048, 256, 4, 4, 2, 6, NC, false, true, false, false, 64) T2("GLU", 2048, 256, 4, 4, 2, 4, NC, true, true, false, false, 64) T2("GLU", 2048, 256, 4, 4, 2, 4, NC, false, true, false, false, 64) T2("GLU", 2048, 256, 4, 2, 2, 8, NC, false, true, false, false, 128) T2("GLU", 2048, 256, 4, 2, 2, 6, NC, false, true, false, false, 90)
    T2("GLU", 2048, 256, 4, 2, 2, 6, NC, false, true, false, false, 64) T2("GLU", 2048, 256, 4, 2, 4, 6, NC, false, true, false, false, 90) T2("GLU", 2048, 256, 4, 1, 2, 8, NC, false, true, false, false, 120) T2("GLU", 2048, 256, 4, 1, 2, 6, NC, false, true, false, false, 90) T2("GLU", 2048, 256, 4, 2, 4, 6, NC, false, true, false, false, 64)
    if constexpr (NC == 2) { T2("hc_down prod", 8192, 260, 16, 4, 2, 2, NC, false, false, true, false, 30) } else { T2("hc_down prod", 8192, 260, 16, 4, 2, 1, NC, true, false, true, false, 15) }
    T2("hc_down", 8192, 260, 16, 4, 2, 2, NC, false, false, true, false, 60) T2("hc_down", 8192, 260, 16, 2, 1, 2, NC, false, false, true, false, 30) T2("hc_down", 8192, 260, 16, 2, 1, 1, NC, false, false, true, false, 30) T2("hc_down", 8192, 260, 16, 2, 1, 1, NC, false, false, true, false, 45) T2("hc_down", 8192, 260, 16, 2, 2, 1, NC, false, false, true, false, 30) T2("hc_down", 8192, 260, 16, 2, 1, 1, NC, true, false, true, false, 30)
    T2("hc_down", 8192, 260, 16, 3, 1, 1, NC, false, false, true, false, 30) T2("hc_down", 8192, 260, 16, 3, 3, 1, NC, false, false, true, false, 30) T2("hc_down", 8192, 260, 16, 2, 1, 2, NC, false, false, true, false, 60) T2("hc_down", 8192, 260, 16, 4, 1, 1, NC, false, false, true, false, 30)
    if constexpr (NC == 2) { rep("wo q8r<2,2,8> (prod cc 3.7)", [&](int i) { kepler_gemv_q8r<2, 2, 8, 2, false><<<1024, 64>>>(mk(i, 2048, 2048)); }); T2("wo prod cc 3.5", 2048, 2048, 4, 8, 2, 6, NC, false, false, false, false, 90) } else { T2("wo prod", 2048, 2048, 4, 8, 2, 4, NC, true, false, false, false, 60) }
    T2("wo", 2048, 2048, 4, 4, 2, 6, NC, false, false, false, false, 90) T2("wo", 2048, 2048, 4, 4, 2, 6, NC, true, false, false, false, 90) T2("wo", 2048, 2048, 4, 4, 1, 6, NC, false, false, false, false, 90) T2("wo", 2048, 2048, 4, 2, 2, 6, NC, false, false, false, false, 90) T2("wo", 2048, 2048, 4, 4, 2, 4, NC, true, false, false, false, 90) T2("wo", 2048, 2048, 4, 4, 2, 4, NC, true, false, false, false, 60) T2("wo", 2048, 2048, 4, 4, 2, 4, NC, true, false, false, false, 120) T2("wo", 2048, 2048, 4, 4, 2, 4, NC, true, false, false, false, 150) T2("wo", 2048, 2048, 4, 8, 2, 4, NC, true, false, false, false, 90) T2("wo", 2048, 2048, 4, 8, 2, 4, NC, true, false, false, false, 120)
}
int main(int argc, char ** argv) {
    srand(1); cold_init();
    std::vector<uint16_t> h(NT*gap/2 + (8 << 20)); for (auto & v : h) v = (uint16_t) (0x1000 + rand() % 0x2000);
    CK(cudaMalloc(&W, h.size()*2)); CK(cudaMemcpy(W, h.data(), h.size()*2, cudaMemcpyHostToDevice));
    std::vector<float> x(1 << 18); for (auto & v : x) v = rand()/(float) RAND_MAX*2 - 1;
    CK(cudaMalloc(&X, x.size()*4)); CK(cudaMemcpy(X, x.data(), x.size()*4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&E, x.size()*4)); CK(cudaMemcpy(E, x.data(), x.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&SM, 1 << 16)); CK(cudaMemcpy(SM, x.data(), 1 << 16, cudaMemcpyHostToDevice)); CK(cudaMalloc(&Y, 1 << 20)); CK(cudaMalloc(&ID, 1 << 16)); CK(cudaMalloc(&CNT, 4)); CK(cudaMemset(CNT, 0, 4));
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("%s\n", p.name);
    all<2>(); all<3>();
}
