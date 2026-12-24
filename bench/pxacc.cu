// Expert kernels that keep x in registers and decode with fewer instructions, against production, warm and cold (bench/cold.cuh).
// Shapes per card: gate + up GLU [2048 x 256] iq4_xs / q4_K, down [256 x 2048] q4_K / q5_K, 8 experts per token, 2 tokens.
#include "cold.cuh"
static constexpr int NE = 128, NU = 8, NSET = 64;

static int * ID; static float * X, * Y; static char * W; static size_t WB;
static kg_args mk(int i, bool glu, int BB) {
    kg_args a = {}; a.nb = glu ? 8 : 1; a.nrows = glu ? 256 : 2048; a.row_stride = a.nb*BB; a.s_expert = a.nrows*a.row_stride; a.W = W; a.W2 = W + NE*a.s_expert; a.x = X; a.y = Y;
    a.ids = ID + (i % NSET)*16; a.ids_s0 = 1; a.ids_s1 = 8; a.n_used = 8; a.ne11 = glu ? 1 : 8; a.s_x_slot = glu ? 0 : 256; a.s_x_tok = 2048; a.s_y_slot = a.nrows; a.s_y_tok = 8*a.nrows; return a;
}
static std::vector<float> REF;
template <typename F> static void rep(const char * n, bool glu, int BB, bool ref, F f) {
    const int ny = 16*(glu ? 256 : 2048); std::vector<float> o(ny); double e = 0, m = 0;
    CK(cudaMemset(Y, 0, ny*4)); f(mk(0, glu, BB)); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(o.data(), Y, ny*4, cudaMemcpyDeviceToHost));
    if (ref) REF = o;
    for (int i = 0; i < ny; ++i) { e = fmax(e, fabs(o[i] - REF[i])); m = fmax(m, fabs(REF[i])); if (o[i] != o[i]) e = INFINITY; }
    const double w = cold_tm([&](int i) { f(mk(i, glu, BB)); }), c = cold_time([&](int i) { f(mk(i, glu, BB)); });
    printf("  %-28s warm %6.2f  cold %6.2f us  err %.1e of %.1e\n", n, w, c, e, m); fflush(stdout);
}
static void fill(int BB, bool iq4) {
    std::vector<uint8_t> h(WB); for (auto & v : h) v = rand();
    for (size_t o = 0; o + BB <= WB; o += BB) { h[o] = rand(); h[o + 1] = 0x20 + rand() % 4; if (!iq4) { h[o + 2] = rand(); h[o + 3] = 0x24 + rand() % 4; } }
    CK(cudaMemcpy(W, h.data(), WB, cudaMemcpyHostToDevice));
}
#define GP(K, NW, RH) [&](const kg_args & a) { K<<<dim3(256/(NW*RH), 16), NW*32>>>(a); }
#define GX(F, RP, M, G) rep("GLU x-reg <" #RP "," #M "> grid " #G, true, kx_fmt<F>::BB, false, [&](const kg_args & a) { kx_glu<F, RP, M><<<dim3(G, 16), 64>>>(a); });
#define DP(Q5, R, NW, M) rep("down prod <" #R "," #NW "," #M ">", false, Q5 ? 176 : 144, R == 4 && NW == 2, [&](const kg_args & a) { kepler_gemv_q45_K<Q5, R, NW, M, 1><<<dim3((512/R + NW - 1)/NW, 16), NW*32>>>(a); });
#define DX(F, R, NW, M, G) rep("down x-reg <" #R "," #NW "," #M "> grid " #G, false, kx_fmt<F>::BB, false, [&](const kg_args & a) { kx_down<F, R, NW, M><<<dim3(G, 16), NW*32>>>(a); });
int main() {
    srand(1); cold_init(); cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("== %s\n", p.name);
    WB = (size_t) 2*NE*256*8*144; CK(cudaMalloc(&W, WB)); CK(cudaMalloc(&X, 1 << 16)); CK(cudaMalloc(&Y, 1 << 18)); CK(cudaMalloc(&ID, NSET*16*4));
    std::vector<int> id(NSET*16); for (auto & v : id) v = rand() % NE; CK(cudaMemcpy(ID, id.data(), id.size()*4, cudaMemcpyHostToDevice));
    std::vector<float> x(1 << 14); for (auto & v : x) v = rand()/(float) RAND_MAX - 0.5f; CK(cudaMemcpy(X, x.data(), 1 << 16, cudaMemcpyHostToDevice));

    static const int kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    auto half = [](uint16_t h) { const int e = (h >> 10) & 31, m = h & 1023; const double v = e ? ldexp(1.0 + m/1024.0, e - 15) : ldexp(m/1024.0, -14); return h >> 15 ? -v : v; };
    for (int f = 0; f < 2; ++f) {
        const int BB = f ? 144 : 136; fill(BB, !f); std::vector<uint8_t> h(WB); CK(cudaMemcpy(h.data(), W, WB, cudaMemcpyDeviceToHost));
        const kg_args a = mk(0, true, BB); std::vector<double> up(16*256), ga(16*256);
        for (int c = 0; c < 16; ++c) for (int g = 0; g < 2; ++g) for (int r = 0; r < 256; ++r) {
            const uint8_t * row = h.data() + (g ? NE*a.s_expert : 0) + id[c]*a.s_expert + r*a.row_stride; const float * xx = x.data() + (c/8)*2048; double acc = 0;
            for (int b = 0; b < 8; ++b, row += BB, xx += 256) {
                if (!f) { const double d = half(row[0] | row[1] << 8); const uint8_t * sl = row + 4, * qs = row + 8; const int shh = row[2] | row[3] << 8;
                    for (int s = 0; s < 8; ++s) { const int ls = ((sl[s/2] >> (4*(s & 1))) & 15) | (((shh >> 2*s) & 3) << 4); double t = 0;
                        for (int i = 0; i < 16; ++i) { t += kv[qs[16*s + i] & 15]*(double) xx[32*s + i] + kv[qs[16*s + i] >> 4]*(double) xx[32*s + 16 + i]; } acc += d*(ls - 32)*t; }
                } else { const double d = half(row[0] | row[1] << 8), dm = half(row[2] | row[3] << 8); const uint8_t * sc = row + 4, * qs = row + 16;
                    int S[8], Mn[8]; for (int i = 0; i < 4; ++i) { S[i] = sc[i] & 63; Mn[i] = sc[4 + i] & 63; S[4 + i] = (sc[8 + i] & 15) | ((sc[i] >> 6) << 4); Mn[4 + i] = (sc[8 + i] >> 4) | ((sc[4 + i] >> 6) << 4); }
                    for (int s = 0; s < 8; ++s) { double t = 0, sx = 0; for (int i = 0; i < 32; ++i) { const int q = qs[64*(s/2)/2 + i], n = s & 1 ? q >> 4 : q & 15; t += n*(double) xx[32*s + i]; sx += xx[32*s + i]; } acc += d*S[s]*t - dm*Mn[s]*sx; } }
            }
            (g ? ga : up)[c*256 + r] = acc;
        }
        auto cmp = [&](const char * n, auto k) { CK(cudaMemset(Y, 0, 16*1024)); k(a); CK(cudaDeviceSynchronize()); std::vector<float> o(4096); CK(cudaMemcpy(o.data(), Y, 16384, cudaMemcpyDeviceToHost));
            double e2 = 0, r2 = 0, mx = 0; for (int i = 0; i < 4096; ++i) { const double r = ga[i]/(1 + exp(-ga[i]))*up[i], e = o[i] - r; e2 += e*e; r2 += r*r; mx = fmax(mx, fabs(e)); }
            printf("  %-30s rms error / rms value %.2e   max error %.2e\n", n, sqrt(e2/r2), mx); };
        printf(" %s against double\n", f ? "q4_K" : "iq4_xs");
        if (!f) { cmp("iq4 old <2,4,8>", GP((kepler_gemv_iq4_xs<2, 4, 8, true>), 4, 1)); cmp("iq4 old <4,4,4>", GP((kepler_gemv_iq4_xs<4, 4, 4, true>), 4, 2)); cmp("iq4 new", [&](const kg_args & a) { kx_glu<0, 1, 12><<<dim3(64, 16), 64>>>(a); }); }
        else { cmp("q4 old <4,2,10>", GP((kepler_gemv_q45_K<false, 4, 2, 10, 4, true>), 2, 2)); cmp("q4 new", [&](const kg_args & a) { kx_glu<1, 2, 12><<<dim3(64, 16), 64>>>(a); }); }
    }
}
