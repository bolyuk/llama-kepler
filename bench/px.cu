// Expert kernels that keep x in registers and decode with fewer instructions, against production, warm and cold (bench/cold.cuh).
// Shapes per card: gate + up GLU [2048 x 256] iq4_xs / q4_K, down [256 x 2048] q4_K / q5_K, 8 experts per token, 2 tokens.
#include "cold.cuh"
static constexpr int NE = 128, NU = 8, NSET = 64;

static __device__ __forceinline__ uint32_t kx_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }

static __device__ __forceinline__ void kx_iq4nl(const uint32_t q, uint32_t & t0, uint32_t & t1) {
    const uint32_t k = q & 0x77777777u, sel = ((q >> 1) & 0x44444444u) + 0x32103210u, kh = k >> 16;
    t0 = kx_prmt(kx_prmt(KG_IQ4NL_B0, KG_IQ4NL_B1, k),  kx_prmt(KG_IQ4NL_B2, KG_IQ4NL_B3, k),  sel);
    t1 = kx_prmt(kx_prmt(KG_IQ4NL_B0, KG_IQ4NL_B1, kh), kx_prmt(KG_IQ4NL_B2, KG_IQ4NL_B3, kh), sel >> 16);
}

// F: 0 iq4_xs, 1 q4_K, 2 q5_K. One lane decodes the 32 weights of segment s (0..7) of a 256-weight block
template <int F> struct kx_fmt { static constexpr int BB = F == 0 ? 136 : F == 1 ? 144 : 176; };

template <int F> struct kx_lane { // what depends on the lane only
    int s; uint32_t selH, sh, mH, mC;
    __device__ __forceinline__ kx_lane(int s_) : s(s_) {
        if (F) {
            const int j = s >> 1, b = (j & 1)*2;
            selH = (0x5410u + b*0x1111u); sh = j >= 2 ? 2 : 0; mH = j >= 2 ? 0x30303030u : 0x3F3F3F3Fu; mC = j >= 2 ? 0x0F0F0F0Fu : 0u;
        }
    }
};
template <int F> struct kx_row { uint4 q, h; uint4 q5; uint2 a, b, c; };

template <int F> static __device__ __forceinline__ void kx_load(kx_row<F> & w, const char * p, const kx_lane<F> & l) {
    if (F == 0) {
        const uint2 * c = (const uint2 *) (p + 16*l.s);
        w.a = __ldcg((const uint2 *) p); w.b = __ldg(c + 1); w.c = __ldg(c + 2);
    } else {
        w.q = __ldg((const uint4 *) (p + (F == 2 ? 48 : 16)) + l.s);
        if (F == 2) w.q5 = __ldg((const uint4 *) (p + 16) + (l.s & 1));
        w.h = __ldcg((const uint4 *) p);
    }
}
struct kx_x { float4 v[8]; float s0, s1; };
template <int F> static __device__ __forceinline__ void kx_loadx(kx_x & x, const float * xb, const int s) { // xb = x of the block
    const float4 * p = (const float4 *) (xb + (F ? 64*(s >> 1) + 16*(s & 1) : 32*s));
    float a[2] = {0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 8; ++i) x.v[i] = __ldg(p + (F && i >= 4 ? i + 4 : i));
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i >> 2] += (x.v[i].x + x.v[i].y) + (x.v[i].z + x.v[i].w);
    x.s0 = F ? a[0] : 32896.0f*(a[0] + a[1]); x.s1 = a[1];
}
template <int F> static __device__ __forceinline__ float kx_dot(const kx_row<F> & w, const kx_x & x, const kx_lane<F> & l) {
    if (F == 0) {
        const uint32_t qq[4] = {w.b.x, w.b.y, w.c.x, w.c.y};
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t t0, t1; kx_iq4nl(qq[i], t0, t1); const float4 p = x.v[i], q = x.v[4 + i];
            sum = fmaf(KG_B2F16(t0, 0), p.x, sum); sum = fmaf(KG_B2F16(t0, 1), q.x, sum);
            sum = fmaf(KG_B2F16(t0, 2), p.y, sum); sum = fmaf(KG_B2F16(t0, 3), q.y, sum);
            sum = fmaf(KG_B2F16(t1, 0), p.z, sum); sum = fmaf(KG_B2F16(t1, 1), q.z, sum);
            sum = fmaf(KG_B2F16(t1, 2), p.w, sum); sum = fmaf(KG_B2F16(t1, 3), q.w, sum);
        }
        const int ls = ((w.a.y >> (4*l.s)) & 0xF) | (((w.a.x >> (16 + 2*l.s)) & 3) << 4);
        return __half2float(__ushort_as_half((unsigned short) (w.a.x & 0xFFFF))) * (float) (ls - 32) * fmaf(65536.0f, sum, -x.s0);
    }
    const uint32_t qq[4] = {w.q.x, w.q.y, w.q.z, w.q.w}, hh[4] = {w.q5.x, w.q5.y, w.q5.z, w.q5.w};
    float al = 0.0f, ah = 0.0f; const int j2 = l.s & 6;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t tl = qq[i] & 0x0F0F0F0Fu, th = (qq[i] >> 4) & 0x0F0F0F0Fu;
        if (F == 2) { const uint32_t h = hh[i] >> j2; tl |= (h << 4) & 0x10101010u; th |= (h << 3) & 0x10101010u; }
        const float4 a = x.v[i], c = x.v[4 + i];
        al = fmaf(KG_NIB2F(tl, 0), a.x, al); al = fmaf(KG_NIB2F(tl, 1), a.y, al); al = fmaf(KG_NIB2F(tl, 2), a.z, al); al = fmaf(KG_NIB2F(tl, 3), a.w, al);
        ah = fmaf(KG_NIB2F(th, 0), c.x, ah); ah = fmaf(KG_NIB2F(th, 1), c.y, ah); ah = fmaf(KG_NIB2F(th, 2), c.z, ah); ah = fmaf(KG_NIB2F(th, 3), c.w, ah);
    }
    // the 6-bit scales and mins of sub-blocks 2j, 2j+1 as bytes (scl, sch, ml, mh)
    const uint32_t H = kx_prmt(w.h.y, w.h.z, l.selH), C = kx_prmt(w.h.w, w.h.w >> 4, l.selH);
    const uint32_t U = ((H >> l.sh) & l.mH) | (C & l.mC);
    const float scl = (float) (U & 0xFF), sch = (float) ((U >> 8) & 0xFF), ml = (float) ((U >> 16) & 0xFF), mh = (float) (U >> 24);
    const float d = __half2float(__ushort_as_half((unsigned short) (w.h.x & 0xFFFF))), dm = __half2float(__ushort_as_half((unsigned short) (w.h.x >> 16)));
    return fmaf(d*256.0f, fmaf(scl, al - 0.5f*x.s0, sch*(ah - 0.5f*x.s1)), -dm*fmaf(ml, x.s0, mh*x.s1));
}
// acc[0..R-1] -> sums over the L lanes of a group; lane i*(L/R) ends with sum i in acc[0] (R <= L, powers of 2)
template <int R, int L> static __device__ __forceinline__ void kx_reduce(float * acc, const int lane) {
    int len = R;
#pragma unroll
    for (int o = L/2; o >= 1; o >>= 1) {
        if (len > 1) {
            const bool up = lane & o; const int h = len >> 1;
#pragma unroll
            for (int i = 0; i < R/2; ++i) if (i < h) {
                const float snd = up ? acc[i] : acc[i + h], keep = up ? acc[i + h] : acc[i];
                acc[i] = keep + __shfl_xor_sync(0xffffffff, snd, o, 32);
            }
            len = h;
        } else acc[0] += __shfl_xor_sync(0xffffffff, acc[0], o, 32);
    }
}

// gate + up: 64 lanes hold all of x (K = 2048) and walk over RP rows of both matrices at a time
template <int F, int RP, int MINB>
static __global__ void __launch_bounds__(64, MINB) kx_glu(const kg_args a) {
    constexpr int R = 2*RP;
    __shared__ float red[2][2][R];
    const int tid = threadIdx.x, lane = tid & 31, ib = tid >> 3;
    const char * W, * W2; const float * xb; float * y;
    kg_channel(a, W, xb, y, &W2);
    const kx_lane<F> l(tid & 7); kx_x x; kx_loadx<F>(x, xb + ib*256, l.s);
    W += ib*kx_fmt<F>::BB; W2 += ib*kx_fmt<F>::BB;
    int buf = 0;
    for (int row0 = blockIdx.x*RP; row0 < a.nrows; row0 += gridDim.x*RP) {
        kx_row<F> w[R]; float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) kx_load<F>(w[r], (r >= RP ? W2 : W) + (uint32_t) min(row0 + r % RP, a.nrows - 1)*(uint32_t) a.row_stride, l);
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = kx_dot<F>(w[r], x, l);
        kx_reduce<R, 32>(acc, lane);
        if (lane % (32/R) == 0) red[buf][tid >> 5][lane/(32/R)] = acc[0];
        __syncthreads();
        if (tid < RP && row0 + tid < a.nrows)
            y[row0 + tid] = kg_swiglu(red[buf][0][RP + tid] + red[buf][1][RP + tid], red[buf][0][tid] + red[buf][1][tid]);
        buf ^= 1;
    }
}
// down, K = 256: 8 lanes hold all of x, every warp walks over 4 groups of R rows at a time
template <int F, int R, int NW, int MINB>
static __global__ void __launch_bounds__(NW*32, MINB) kx_down(const kg_args a) {
    const int lane = threadIdx.x & 31, grp = lane >> 3;
    const char * W; const float * xb; float * y;
    kg_channel(a, W, xb, y);
    const kx_lane<F> l(lane & 7); kx_x x; kx_loadx<F>(x, xb, l.s);
    for (int row0 = (blockIdx.x*NW + threadIdx.x/32)*4*R; row0 < a.nrows; row0 += gridDim.x*NW*4*R) {
        const int g0 = row0 + grp*R; kx_row<F> w[R]; float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) kx_load<F>(w[r], W + (uint32_t) min(g0 + r, a.nrows - 1)*(uint32_t) a.row_stride, l);
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = kx_dot<F>(w[r], x, l);
        kx_reduce<R, 8>(acc, lane & 7);
        if ((lane & 7) % (8/R) == 0) { const int i = g0 + (lane & 7)/(8/R); if (i < a.nrows) y[i] = acc[0]; }
    }
}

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
    printf(" iq4_xs GLU\n"); fill(136, true);
    rep("GLU prod <2,4,8>", true, 136, true, GP((kepler_gemv_iq4_xs<2, 4, 8, true>), 4, 1));
    rep("GLU prod <4,4,4>", true, 136, false, GP((kepler_gemv_iq4_xs<4, 4, 4, true>), 4, 2));
    GX(0, 1, 8, 64) GX(0, 1, 12, 64) GX(0, 1, 8, 32) GX(0, 1, 16, 64) GX(0, 2, 8, 64) GX(0, 2, 8, 32) GX(0, 2, 10, 64) GX(0, 2, 16, 64) GX(0, 4, 8, 64)
    printf(" q4_K GLU\n"); fill(144, false);
    rep("GLU prod <4,2,10>", true, 144, true, GP((kepler_gemv_q45_K<false, 4, 2, 10, 4, true>), 2, 2));
    rep("GLU prod <4,4,4>", true, 144, false, GP((kepler_gemv_q45_K<false, 4, 4, 4, 4, true>), 4, 2));
    GX(1, 1, 8, 64) GX(1, 1, 12, 64) GX(1, 1, 8, 32) GX(1, 1, 16, 64) GX(1, 2, 8, 64) GX(1, 2, 8, 32) GX(1, 2, 10, 64) GX(1, 2, 16, 64) GX(1, 4, 8, 64)
    printf(" q4_K down\n");
    DP(false, 4, 2, 10) DP(false, 4, 8, 2)
    DX(1, 2, 2, 8, 32) DX(1, 2, 2, 8, 64) DX(1, 2, 2, 12, 32) DX(1, 4, 2, 8, 32) DX(1, 4, 2, 8, 64) DX(1, 4, 2, 10, 32) DX(1, 4, 2, 16, 32) DX(1, 4, 4, 4, 16) DX(1, 4, 4, 4, 32) DX(1, 4, 4, 8, 16) DX(1, 1, 2, 12, 32) DX(1, 1, 2, 12, 64)
    printf(" q5_K down\n"); fill(176, false);
    DP(true, 4, 2, 10) DP(true, 4, 8, 2)
    DX(2, 2, 2, 8, 32) DX(2, 2, 2, 8, 64) DX(2, 2, 2, 12, 32) DX(2, 4, 2, 8, 32) DX(2, 4, 2, 8, 64) DX(2, 4, 2, 10, 32) DX(2, 4, 2, 16, 32) DX(2, 4, 4, 4, 16) DX(2, 4, 4, 4, 32) DX(2, 4, 4, 8, 16) DX(2, 1, 2, 12, 32) DX(2, 1, 2, 12, 64)
}
