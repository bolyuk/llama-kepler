// hc_down_inject [8192 x 260] + scale + silu + hc_up [256 x 8192] + gated HC_PRE: production pair of kernels vs one kernel.
// The fused kernel: grid blocks of 512 threads, all resident at once (2 per SMX). Phase 1 = rows of hc_down (as
// kepler_gemv_q8r_t2<16, 2, 1, ...>), device-memory counter as a barrier between the phases (epoch based, so a replayed CUDA
// graph is safe), phase 2 = hc_up + HC_PRE (as kepler_gemv_q8r_hc_pre_t2), first weights loaded before the wait.
// Build like bench/hcpre.cu; run: CUDA_VISIBLE_DEVICES=<d> ./hcfuse
#include "cold.cuh"

struct hf_args {
    const char * Wd; const char * Wu; const float * xn; float * lo; float * silu; float * dst; int * ctr;
    int64_t s_xn_tok, s_lo_tok, s_silu_tok, s_dst_tok; int nrows, n_silu, n_embd; float scale_lo, scale_pre;
};

// PF1: next hc_down weights loaded ahead; PF2: same for hc_up; EARLY: first hc_up weights loaded before the barrier
template <int RPW, int MINB, int NC, bool PF1, bool PF2, bool EARLY>
static __global__ void __launch_bounds__(512, MINB) hc_fused(const hf_args a) {
    constexpr int NW = 16, V = RPW*NC, VP = kg_p2<V>::v;
    __shared__ float red[2][NW][VP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int epoch = *(const volatile int *) a.ctr;
    {
        const int sub = tid & 1, b = tid >> 1;
        const int64_t rs = 256*34, qoff = 2*256 + 32*b + 16*sub;
        float4 xv[NC][4];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 * xp = (const float4 *) (a.xn + c*a.s_xn_tok + 32*b + 16*sub);
#pragma unroll
            for (int i = 0; i < 4; ++i) xv[c][i] = __ldg(xp + i);
        }
        const int ngroups = (a.nrows + RPW - 1)/RPW;
        int buf = 0;
        uint4 pq; half pd;
        auto ld = [&](const int row) {
            const char * rp = a.Wd + (int64_t) min(row, a.nrows - 1)*rs;
            pd = __ldg((const half *) rp + b); pq = __ldg((const uint4 *) (rp + qoff));
        };
        if (PF1 && (int) blockIdx.x < ngroups) ld(blockIdx.x*RPW);
        for (int g = blockIdx.x; g < ngroups; g += gridDim.x) {
            const int row0 = g*RPW;
            float acc[VP];
#pragma unroll
            for (int v = 0; v < VP; ++v) acc[v] = 0.0f;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                uint4 q; float d;
                if (PF1) {
                    q = pq; d = __half2float(pd);
                    if (r + 1 < RPW) ld(row0 + r + 1);
                    else if (g + (int) gridDim.x < ngroups) ld((g + gridDim.x)*RPW);
                } else { ld(row0 + r); q = pq; d = __half2float(pd); }
                const uint32_t ws[4] = {q.x, q.y, q.z, q.w};
                float s[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float f0, f1, f2, f3; kg_i8x4_to_f4(ws[i], f0, f1, f2, f3);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        s[c] = fmaf(f0, xv[c][i].x, s[c]); s[c] = fmaf(f1, xv[c][i].y, s[c]);
                        s[c] = fmaf(f2, xv[c][i].z, s[c]); s[c] = fmaf(f3, xv[c][i].w, s[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[r*NC + c] = d*s[c];
            }
            int len = VP;
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                if (len > 1) {
                    const bool up = lane & o; const int h = len >> 1;
#pragma unroll
                    for (int i = 0; i < 16; ++i) if (i < h) {
                        const float send = up ? acc[i] : acc[i + h], keep = up ? acc[i + h] : acc[i];
                        acc[i] = keep + __shfl_xor_sync(0xffffffff, send, o, 32);
                    }
                    len = h;
                } else acc[0] += __shfl_xor_sync(0xffffffff, acc[0], o, 32);
            }
            constexpr int SP = 32/VP;
            if (lane % SP == 0) red[buf][warp][lane/SP] = acc[0];
            __syncthreads();
            if (tid < RPW*NC) {
                const int rr = tid/NC, cc = tid % NC, row = row0 + rr;
                if (row < a.nrows) {
                    float u = 0.0f;
#pragma unroll
                    for (int w = 0; w < NW; ++w) u += red[buf][w][tid];
                    u *= a.scale_lo;
                    a.lo[cc*a.s_lo_tok + row] = u;
                    if (row < a.n_silu) a.silu[cc*a.s_silu_tok + row] = u/(1.0f + expf(-u));
                }
            }
            buf ^= 1;
        }
    }
    // phase 2 state
    const int ll = lane & 15, sub = lane >> 4, b = ll >> 1, hb = ll & 1;
    float pd[2]; uint4 pq[2];
    auto ld2 = [&](const int ie) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const char * rp = a.Wu + (int64_t) ((2*sub + h)*a.n_embd + ie)*272;
            pd[h] = __half2float(__ldg((const half *) rp + b)); pq[h] = __ldg((const uint4 *) (rp + 16 + 32*b + 16*hb));
        }
    };
    int ie = blockIdx.x*NW + warp;
    const int step = gridDim.x*NW;
    if (EARLY) ld2(ie);
    // barrier over the grid
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        atomicAdd(a.ctr + 1, 1);
        while (*(const volatile int *) (a.ctr + 1) - epoch < (int) gridDim.x) {}
    }
    __syncthreads();
    // x of phase 2 was written by this kernel: one global read per block into shared memory. Every warp reading it with plain
    // global loads costs 14 us (480 warps on the same 2 KB of L2).
    __shared__ float4 sx[NC][64];
    if (tid < 64*NC) sx[tid/64][tid % 64] = ((const float4 *) (a.silu + (tid/64)*a.s_silu_tok))[tid % 64];
    __syncthreads();
    float4 xv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) xv[c][i] = sx[c][8*b + 4*hb + i];
    }
    const bool up = lane & 8; const int st = 2*sub + (up ? 1 : 0);
    if (PF2 && !EARLY) ld2(ie);
    for (; ie < a.n_embd; ie += step) {
        if (!PF2 && !(EARLY && ie < step)) ld2(ie);
        const uint4 q[2] = {pq[0], pq[1]}; const float d[2] = {pd[0], pd[1]};
        if (PF2 && ie + step < a.n_embd) ld2(ie + step);
        float s[2][NC], xx[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) xx[c] = __ldg(a.xn + st*a.n_embd + c*a.s_xn_tok + ie);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t w[4] = {q[h].x, q[h].y, q[h].z, q[h].w};
#pragma unroll
            for (int c = 0; c < NC; ++c) s[h][c] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float f0, f1, f2, f3; kg_i8x4_to_f4(w[i], f0, f1, f2, f3);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s[h][c] = fmaf(f0, xv[c][i].x, s[h][c]); s[h][c] = fmaf(f1, xv[c][i].y, s[h][c]);
                    s[h][c] = fmaf(f2, xv[c][i].z, s[h][c]); s[h][c] = fmaf(f3, xv[c][i].w, s[h][c]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) s[h][c] *= d[h];
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float t = (up ? s[1][c] : s[0][c]) + __shfl_xor_sync(0xffffffff, up ? s[0][c] : s[1][c], 8);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);
            float v = xx[c]*(1.0f/(1.0f + expf(-t)));
#pragma unroll
            for (int o = 8; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) a.dst[c*a.s_dst_tok + ie] = a.scale_pre*v;
        }
    }
    __syncthreads();
    if (tid == 0) { // last block out publishes the next epoch: ctr[1] keeps growing, ctr[0] follows
        __threadfence();
        if (atomicAdd(a.ctr + 2, 1) == (int) gridDim.x - 1) { a.ctr[2] = 0; a.ctr[0] = epoch + gridDim.x; }
    }
}

static __global__ void empty() {}
static constexpr int N = 2048, NT = 16;
static char * WD, * WU; static float * X, * LO, * SI, * D; static int * CTR;
static int nsm; static bool k37;
template <int NC> static void prod(int i, float * lo, float * si, float * d) {
    kg_args a = {}; a.W = WD + (size_t) ((i*7) % NT)*(260*8704); a.x = X + (i % 4)*4*8192; a.y = lo; a.nb = 256; a.row_stride = 8704; a.nrows = 260;
    a.s_x_tok = 8192; a.s_y_tok = 260; a.fused_out = true; a.out_scale = 0.25f; a.y_silu = si; a.n_silu = 256; a.s_silu_tok = 256;
    if (NC == 2) { if (k37) kepler_gemv_q8r_t2<16, 2, 1, 1, 2, true, false, true><<<2*nsm, 512>>>(a); else kepler_gemv_q8r_t2<16, 2, 1, 2, 2, false, false, true><<<2*nsm, 512>>>(a); }
    if (NC == 3) kepler_gemv_q8r_t2<16, 4, 2, 1, 3, true, false, true><<<nsm*(k37 ? 2 : 1), 512>>>(a);
    if (NC == 1) kepler_gemv_q8r_t2<16, 4, 2, 2, 1, false, false, true><<<2*nsm, 512>>>(a);
    kg_args u = {}; u.W = WU + (size_t) ((i*7) % NT)*(8192*272); u.x = si; u.row_stride = 272; u.nrows = 8192; u.nb = 8; u.s_x_tok = 256;
    const float * xn = a.x;
    if (NC == 1) kepler_gemv_q8r_hc_pre<8, 4, 8, 1><<<N/4, 128>>>(u, xn, d, N, (int64_t) N, (int64_t) 4*N, (int64_t) N, 0.25f);
    else kepler_gemv_q8r_hc_pre_t2<4, 6, NC><<<N/4, 128>>>(u, xn, d, N, (int64_t) N, (int64_t) 4*N, (int64_t) N, 0.25f);
}
template <int R, int M, int NC, bool P1, bool P2, bool E> static void fused(int i, int grid, float * lo, float * si, float * d) {
    hf_args a = {}; a.Wd = WD + (size_t) ((i*7) % NT)*(260*8704); a.Wu = WU + (size_t) ((i*7) % NT)*(8192*272); a.xn = X + (i % 4)*4*8192; a.lo = lo; a.silu = si; a.dst = d; a.ctr = CTR;
    a.s_xn_tok = 8192; a.s_lo_tok = 260; a.s_silu_tok = 256; a.s_dst_tok = N; a.nrows = 260; a.n_silu = 256; a.n_embd = N; a.scale_lo = 0.25f; a.scale_pre = 0.25f;
    hc_fused<R, M, NC, P1, P2, E><<<grid, 512>>>(a);
}
static std::vector<float> get(const float * p, size_t n) { std::vector<float> v(n); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(v.data(), p, n*4, cudaMemcpyDeviceToHost)); return v; }
template <int R, int M, int NC, bool P1, bool P2, bool E> static void test(int occ) {
    int bad = 0;
    for (int i = 0; i < 8; ++i) {
        prod<NC>(i, LO, SI, D); auto l0 = get(LO, 260*NC), d0 = get(D, N*NC);
        CK(cudaMemset(D, 0, N*4*4)); CK(cudaMemset(SI, 0, 4096)); CK(cudaMemset(LO, 0, 4200));
        fused<R, M, NC, P1, P2, E>(i, occ*nsm, LO, SI, D); auto l1 = get(LO, 260*NC), d1 = get(D, N*NC);
        for (size_t k = 0; k < d0.size(); ++k) bad += memcmp(&d0[k], &d1[k], 4) != 0;
        for (size_t k = 0; k < l0.size(); ++k) bad += memcmp(&l0[k], &l1[k], 4) != 0;
    }
    auto f = [&](int i) { fused<R, M, NC, P1, P2, E>(i, occ*nsm, LO, SI, D); };
    printf("  NC%d fused R%d occ%d pf1 %d pf2 %d early %d  warm %6.2f  cold %6.2f us  diff bits %d\n", NC, R, occ, P1, P2, E, cold_tm(f), cold_time(f), bad);
}
template <int NC> static void base() {
    auto f = [&](int i) { prod<NC>(i, LO, SI, D); };
    printf("  NC%d production pair                 warm %6.2f  cold %6.2f us\n", NC, cold_tm(f), cold_time(f));
}
int main() {
    srand(1); cold_init();
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); nsm = p.multiProcessorCount; k37 = p.minor == 7; printf("%s cc %d.%d, %d SMX\n", p.name, p.major, p.minor, nsm);
    auto mkw = [&](char ** W, size_t rows, int nb) {
        const size_t rs = nb*34; std::vector<char> h(rows*rs*NT);
        for (size_t r = 0; r < rows*NT; ++r) { char * q = h.data() + r*rs; for (int b = 0; b < nb; ++b) ((uint16_t *) q)[b] = 0x0400 + rand() % 0x1000; for (size_t i = 2*nb; i < rs; ++i) q[i] = (char) (rand() % 255 - 127); }
        CK(cudaMalloc(W, h.size())); CK(cudaMemcpy(*W, h.data(), h.size(), cudaMemcpyHostToDevice));
    };
    mkw(&WD, 260, 256); mkw(&WU, 8192, 8);
    std::vector<float> x(4*4*8192); for (auto & v : x) v = rand()/(float) RAND_MAX*2 - 1;
    CK(cudaMalloc(&X, x.size()*4)); CK(cudaMemcpy(X, x.data(), x.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&LO, 1 << 16)); CK(cudaMalloc(&SI, 1 << 16)); CK(cudaMalloc(&D, 1 << 16)); CK(cudaMalloc(&CTR, 256)); CK(cudaMemset(CTR, 0, 256));
    printf("  empty warm %.2f cold %.2f, filler %.1f us\n", cold_tm([&](int) { empty<<<1, 1>>>(); }), cold_time([&](int) { empty<<<1, 1>>>(); }), cold_t0);
    base<2>();
    test<2, 2, 2, false, false, false>(2); test<2, 2, 2, false, false, true>(2); test<2, 2, 2, false, true, false>(2); test<2, 2, 2, false, true, true>(2);
    test<2, 2, 2, true, true, true>(2); test<2, 2, 2, true, false, true>(2); test<1, 2, 2, false, true, true>(2); test<1, 2, 2, true, true, true>(2);
    if (k37) { test<2, 2, 2, false, true, true>(4); test<2, 2, 2, true, true, true>(4); test<1, 2, 2, true, true, true>(4); }
    base<1>(); test<2, 2, 1, true, true, true>(2); test<4, 2, 1, false, true, true>(2);
    base<3>(); test<2, 1, 3, true, true, true>(1); test<2, 1, 3, false, true, true>(1); test<4, 1, 3, true, true, true>(1);
}
