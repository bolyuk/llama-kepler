// Joint projections (two shapes) and expert GEMVs of the decode graph with warm and cold instruction caches (bench/cold.cuh), 2 and 3 tokens.
// Build like bench/hcpre.cu
#include "cold.cuh"
static char * W; static float * X, * Y; static int * ID; static const size_t gap = (size_t) 16 << 20; static int cc;
template <typename F> static void rep(const char * n, F f) { printf("  %-46s warm %6.2f  cold %6.2f us\n", n, cold_tm(f, 100), cold_time(f)); fflush(stdout); }
static kg_multi_args mm(int i, bool qsa, int R) {
    kg_multi_args a = {}; a.x = X; a.row_stride = 2176; a.s_x_tok = 2048; a.nb = 64; a.n_mats = qsa ? 3 : 2;
    a.nr0 = qsa ? 4096 : 6144; a.nr1 = qsa ? 256 : 32; a.nr2 = qsa ? 256 : 0;
    a.W0 = W + (size_t) (i % 8)*gap; a.W1 = a.W0 + a.nr0*2176; a.W2 = a.W1 + a.nr1*2176; a.y0 = Y; a.y1 = Y + (1 << 16); a.y2 = Y + (2 << 16); a.sy0 = a.nr0; a.sy1 = a.nr1; a.sy2 = a.nr2;
    a.ng0 = (a.nr0 + R - 1)/R; a.ng1 = a.ng0 + (a.nr1 + R - 1)/R; a.ng2 = a.ng1 + (qsa ? (a.nr2 + R - 1)/R : 0); return a;
}
#define M2(R, RB, M, PF, G) for (int q = 0; q < 2; ++q) rep(q ? "qsa   t2 R" #R " RB" #RB " M" #M " pf" #PF " grid" #G : "joint t2 R" #R " RB" #RB " M" #M " pf" #PF " grid" #G, [&](int i) { kepler_gemv_q8r_t2_multi<4, R, RB, M, NC, PF><<<G, 128>>>(mm(i, q, R)); });
static kg_args ex(int i, int K, int N, int bs, int NC) {
    kg_args a = {}; a.n_used = 8; a.ne11 = 1; a.ids_s0 = 1; a.ids_s1 = 8; a.ids = ID + (i % 32)*64; a.nb = K/256; a.row_stride = a.nb*bs; a.s_expert = (size_t) N*a.row_stride; a.nrows = N;
    a.W = W; a.W2 = W + 256*a.s_expert; if (K == 256) a.W2 = nullptr; a.x = X; a.y = Y; a.s_x_tok = K; a.s_y_slot = N; a.s_y_tok = 8*N; if (K == 256) { a.ne11 = 8; a.s_x_slot = K; a.s_x_tok = 8*K; } return a;
}
#define IQ(R, NW, M) rep("iq4_xs GLU <" #R "," #NW "," #M ">", [&](int i) { kepler_gemv_iq4_xs<R, NW, M, true><<<dim3((256 + NW*R/2 - 1)/(NW*R/2), 8*NC), NW*32>>>(ex(i, 2048, 256, 136, NC)); });
#define QG(R, NW, M) rep("q4_K GLU <" #R "," #NW "," #M ">", [&](int i) { kepler_gemv_q45_K<false, R, NW, M, 4, true><<<dim3((256 + NW*R/2 - 1)/(NW*R/2), 8*NC), NW*32>>>(ex(i, 2048, 256, 144, NC)); });
#define QD(Q5, R, NW, M) rep((Q5) ? "q5_K down <" #R "," #NW "," #M ">" : "q4_K down <" #R "," #NW "," #M ">", [&](int i) { kepler_gemv_q45_K<Q5, R, NW, M, 1><<<dim3((2048 + NW*R*4 - 1)/(NW*R*4), 8*NC), NW*32>>>(ex(i, 256, 2048, Q5 ? 176 : 144, NC)); });
template <int NC> static void all() {
    printf(" %d tokens\n", NC);
    if constexpr (NC == 2) { rep("joint q8r_multi<2,2,8> (prod cc 3.7)", [&](int i) { kepler_gemv_q8r_multi<2, 2, 8, 2><<<3088, 64>>>(mm(i, 0, 2)); }); rep("qsa   q8r_multi<2,2,8> (prod cc 3.7)", [&](int i) { kepler_gemv_q8r_multi<2, 2, 8, 2><<<2304, 64>>>(mm(i, 1, 2)); });
        M2(8, 2, 6, false, 90) }
    else { M2(8, 2, 4, true, 60) M2(8, 2, 4, true, 120) }
    M2(4, 2, 6, false, 90) M2(4, 2, 6, true, 90) M2(4, 2, 4, true, 60) M2(4, 2, 4, true, 90) M2(4, 2, 4, true, 120) M2(4, 2, 4, true, 150) M2(4, 1, 6, false, 90) M2(4, 2, 5, false, 75)
    IQ(4, 4, 4) IQ(2, 4, 4) IQ(2, 4, 8) IQ(4, 2, 8) IQ(4, 8, 2) IQ(2, 8, 4)
    QG(4, 2, 10) QG(4, 8, 2) QG(4, 4, 4) QG(2, 4, 6) QG(2, 2, 10) QG(2, 8, 4) QG(2, 8, 2)
    QD(false, 4, 2, 10) QD(false, 4, 8, 2) QD(false, 2, 4, 6) QD(false, 2, 8, 2) QD(false, 2, 2, 10) QD(true, 4, 2, 10) QD(true, 4, 8, 2) QD(true, 2, 4, 6) QD(true, 2, 8, 2) QD(true, 2, 2, 10)
}
int main() {
    srand(1); cold_init(); const size_t n = (size_t) 8*gap + (32 << 20);
    std::vector<uint16_t> h(n/2); for (auto & v : h) v = (uint16_t) (0x1000 + rand() % 0x2000);
    CK(cudaMalloc(&W, (size_t) 256*256*8*144*2 + (64 << 20))); for (size_t o = 0; o < (size_t) 256*256*8*144*2 + (64 << 20); o += n) CK(cudaMemcpy(W + o, h.data(), std::min(n, (size_t) 256*256*8*144*2 + (64 << 20) - o), cudaMemcpyHostToDevice));
    std::vector<float> x(1 << 16); for (auto & v : x) v = rand()/(float) RAND_MAX*2 - 1;
    CK(cudaMalloc(&X, x.size()*4)); CK(cudaMemcpy(X, x.data(), x.size()*4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&Y, 1 << 20));
    std::vector<int> id(32*64); for (auto & v : id) v = rand() % 256; CK(cudaMalloc(&ID, id.size()*4)); CK(cudaMemcpy(ID, id.data(), id.size()*4, cudaMemcpyHostToDevice));
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("%s\n", p.name);
    all<2>(); all<3>();
}
