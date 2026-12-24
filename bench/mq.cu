// q8r siblings (wqkv_z 6144 rows + ssm_beta_alpha 48 rows, K = 2048, 2 tokens): fewer instructions around the same decode, warm and cold.
// BIAS: 0 = 0x4B000000 + FADD per weight (exact), 1 = 0.5 + u/65536, offset removed once per row with the sum of x
#include "cold.cuh"
struct kq_state { const char * p; int g, m; };

template <bool BIAS, int NC>
static __device__ __forceinline__ void kq_row(const uint4 & q, const float4 (&xv)[NC][4], const float (&sx)[NC], const float d, float * out) {
    const uint32_t ws[4] = {q.x, q.y, q.z, q.w}; float s[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float f0, f1, f2, f3;
        if (BIAS) { const uint32_t u = ws[i] ^ 0x80808080u; f0 = KG_B2F16(u, 0); f1 = KG_B2F16(u, 1); f2 = KG_B2F16(u, 2); f3 = KG_B2F16(u, 3); } else kg_i8x4_to_f4(ws[i], f0, f1, f2, f3);
#pragma unroll
        for (int c = 0; c < NC; ++c) { s[c] = fmaf(f0, xv[c][i].x, s[c]); s[c] = fmaf(f1, xv[c][i].y, s[c]); s[c] = fmaf(f2, xv[c][i].z, s[c]); s[c] = fmaf(f3, xv[c][i].w, s[c]); }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) out[c] = d * (BIAS ? fmaf(65536.0f, s[c], -sx[c]) : s[c]);
}

// all row counts must be multiples of RPW
template <int NW, int RPW, int RB, int MINB, int NC, bool PF, bool BIAS>
static __global__ void __launch_bounds__(NW*32, MINB) kq_multi(const kg_multi_args a) {
    constexpr int NVAL = RPW * NC, VP = NVAL <= 8 ? 8 : NVAL <= 16 ? 16 : 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, b = tid >> 1, hb = tid & 1;
    const uint32_t rs = (uint32_t) a.row_stride, step = gridDim.x*RPW*rs;
    const int ng = a.n_mats == 2 ? a.ng1 : a.ng2, qd = 2*a.nb + 32*b + 16*hb - 2*b; // qs of the row relative to its scale
    __shared__ float red[2][NW][VP];
    float4 xv[NC][4]; float sx[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 * xp = (const float4 *) (a.x + c*a.s_x_tok + 16*tid);
        sx[c] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { xv[c][i] = __ldg(xp + i); if (BIAS) sx[c] += (xv[c][i].x + xv[c][i].y) + (xv[c][i].z + xv[c][i].w); }
        if (BIAS) sx[c] *= 32896.0f;
    }
    // the group a block works on; the matrix changes at most twice in the whole walk
    auto locate = [&](const int g, int & m, const char * & p) {
        m = g < a.ng0 ? 0 : g < a.ng1 ? 1 : 2;
        const int g0 = m == 0 ? 0 : m == 1 ? a.ng0 : a.ng1;
        p = (m == 0 ? a.W0 : m == 1 ? a.W1 : a.W2) + (uint32_t) (g - g0)*RPW*rs + 2*b;
    };
    uint4 pfq[RB]; half pfd[RB];
    auto load = [&](const char * p) {
#pragma unroll
        for (int j = 0; j < RB; ++j) { const char * r = p + j*rs; pfd[j] = __ldg((const half *) r); pfq[j] = __ldg((const uint4 *) (r + qd)); }
    };
    int g = blockIdx.x, m, gend; const char * p;
    if (g >= ng) return;
    locate(g, m, p); gend = m == 0 ? a.ng0 : m == 1 ? a.ng1 : a.ng2;
    if (PF) load(p);
    int buf = 0;
    while (true) {
        const int gc = g, mc = m; const char * pc = p; bool more;
        g += gridDim.x; p += step; more = g < ng;
        if (more && g >= gend) { locate(g, m, p); gend = m == 1 ? a.ng1 : a.ng2; }
        float acc[VP];
#pragma unroll
        for (int v = NVAL; v < VP; ++v) acc[v] = 0.0f;
#pragma unroll
        for (int r = 0; r < RPW; r += RB) {
            uint4 q[RB]; float d[RB];
            if (!PF) load(pc + r*rs);
#pragma unroll
            for (int j = 0; j < RB; ++j) { q[j] = pfq[j]; d[j] = __half2float(pfd[j]); }
            if (PF) { if (r + RB < RPW) load(pc + (r + RB)*rs); else if (more) load(p); }
#pragma unroll
            for (int j = 0; j < RB; ++j) kq_row<BIAS, NC>(q[j], xv, sx, d[j], acc + (r + j)*NC);
        }
        int len = VP;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            if (len > 1) {
                const bool up = lane & o; const int h = len >> 1;
#pragma unroll
                for (int i = 0; i < 16; ++i) if (i < h) { const float snd = up ? acc[i] : acc[i + h], keep = up ? acc[i + h] : acc[i]; acc[i] = keep + __shfl_xor_sync(0xffffffff, snd, o, 32); }
                len = h;
            } else acc[0] += __shfl_xor_sync(0xffffffff, acc[0], o, 32);
        }
        if (lane % (32/VP) == 0) red[buf][warp][lane/(32/VP)] = acc[0];
        __syncthreads();
        if (tid < NVAL) {
            float u = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) u += red[buf][w][tid];
            const int g0 = mc == 0 ? 0 : mc == 1 ? a.ng0 : a.ng1;
            float * y = mc == 0 ? a.y0 : mc == 1 ? a.y1 : a.y2; const int64_t sy = mc == 0 ? a.sy0 : mc == 1 ? a.sy1 : a.sy2;
            y[(tid % NC)*sy + (gc - g0)*RPW + tid/NC] = u;
        }
        buf ^= 1;
        if (!more) break;
    }
}
static char * W; static float * X, * Y; static std::vector<float> REF;
static const size_t GAP = (size_t) 14 << 20;
static kg_multi_args mk(int i, int R0, int R1) {
    kg_multi_args a = {}; a.x = X; a.row_stride = 2176; a.s_x_tok = 2048; a.nb = 64; a.n_mats = 2; a.W0 = W + (i % 12)*GAP; a.W1 = a.W0 + (size_t) R0*2176; a.y0 = Y; a.y1 = Y + 2*R0; a.nr0 = R0; a.nr1 = R1; a.sy0 = R0; a.sy1 = R1; return a;
}
template <typename F> static void rep(const char * n, int R0, int R1, bool ref, F f) {
    const int ny = 2*(R0 + R1); std::vector<float> o(ny); double e = 0, m = 0;
    CK(cudaMemset(Y, 0, ny*4)); f(mk(0, R0, R1)); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(o.data(), Y, ny*4, cudaMemcpyDeviceToHost)); if (ref) REF = o;
    for (int i = 0; i < ny; ++i) { e = fmax(e, fabs(o[i] - REF[i])); m = fmax(m, fabs(REF[i])); if (o[i] != o[i]) e = INFINITY; }
    const double w = cold_tm([&](int i) { f(mk(i, R0, R1)); }, 96), c = cold_time([&](int i) { f(mk(i, R0, R1)); });
    printf("  %-34s warm %6.2f  cold %6.2f us  err %.1e of %.1e\n", n, w, c, e, m); fflush(stdout);
}
#define NEW(RPW, RB, M, PF, BIAS, G) rep("new R" #RPW " RB" #RB " M" #M " pf" #PF " bias" #BIAS " grid " #G, R0, 48, false, [&](kg_multi_args a) { a.ng0 = a.nr0/RPW; a.ng1 = a.ng0 + a.nr1/RPW; a.ng2 = a.ng1; kq_multi<4, RPW, RB, M, 2, PF, BIAS><<<G, 128>>>(a); });
#define OLD(G, REFF) rep("prod <4,4,2,4,2,1> grid " #G, R0, 48, REFF, [&](kg_multi_args a) { a.ng0 = a.nr0/4; a.ng1 = a.ng0 + a.nr1/4; a.ng2 = a.ng1; kepler_gemv_q8r_t2_multi<4, 4, 2, 4, 2, true><<<G, 128>>>(a); });
int main() {
    srand(1); cold_init(); cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("== %s\n", p.name);
    std::vector<uint16_t> h((12*GAP + (1 << 20))/2); for (auto & v : h) v = (uint16_t) (0x1000 + rand() % 0x2000);
    CK(cudaMalloc(&W, h.size()*2)); CK(cudaMemcpy(W, h.data(), h.size()*2, cudaMemcpyHostToDevice)); CK(cudaMalloc(&X, 1 << 16)); CK(cudaMalloc(&Y, 1 << 20));
    std::vector<float> x(1 << 14); for (auto & v : x) v = rand()/(float) RAND_MAX - 0.5f; CK(cudaMemcpy(X, x.data(), 1 << 16, cudaMemcpyHostToDevice));
    for (int R0 : {6144}) {
        printf(" %d + 48 rows (%.1f MB)\n", R0, (R0 + 48)*2176/1e6);
        OLD(90, true) OLD(150, false) OLD(60, false)
        NEW(4, 2, 4, true, false, 90) NEW(4, 2, 4, true, false, 150) NEW(4, 2, 4, true, true, 90) NEW(4, 2, 4, true, true, 150)
        NEW(4, 2, 6, true, false, 90) NEW(4, 2, 6, true, true, 90) NEW(4, 2, 8, false, true, 120) NEW(4, 2, 8, false, true, 180)
        NEW(4, 1, 6, true, true, 90) NEW(4, 4, 4, true, true, 60) NEW(4, 4, 6, false, true, 90) NEW(4, 4, 6, false, true, 150)
        NEW(8, 2, 4, true, true, 60) NEW(8, 2, 6, true, true, 90) NEW(8, 4, 4, true, true, 60) NEW(8, 4, 6, false, true, 90) NEW(8, 2, 6, true, false, 90) NEW(8, 2, 6, true, true, 150)
    }
}
