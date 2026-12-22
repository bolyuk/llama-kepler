// hc_up (q8r, 8192 x 256) + gated HC_PRE for 1-4 tokens: production kernel vs loop interchange vs x kept in registers.
// Question: why does the third token cost +50 %, and can it share more than the weight loads?
// Build (rig, from the tree): nvcc -O3 -DNDEBUG -use_fast_math -extended-lambda -std=c++17 -arch=sm_35 -I ggml/include -I ggml/src
//   -I ggml/src/ggml-cuda hcpre.cu -L build-rig/bin -lggml-cuda -lggml-base -o hcpre. Run: CUDA_VISIBLE_DEVICES=<d> ./hcpre
#include "kepler-gemv.cu"
#include <vector>
#include <cstdio>
#include <cmath>
#include <chrono>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// same math and order as production (bit-identical): a weight word is unpacked once for all tokens, x re-read per token
template <int NW, int MINB, int NC>
static __global__ void __launch_bounds__(NW*32, MINB) hc_ic(const kg_args a, const float * xn, float * dst, const int n_embd,
        const int64_t s_xn, const int64_t s_xn_tok, const int64_t s_dst_tok, const float scale) {
    constexpr int L = 8;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, b = lane % L, sub = lane / L;
    const int ie = blockIdx.x*NW + warp;
    if (ie >= n_embd) return;
    const char * rp = a.W + (int64_t) (sub*n_embd + ie)*a.row_stride;
    const float d = __half2float(__ldg((const half *) rp + b));
    const uint4 * qp = (const uint4 *) (rp + 2*L + 32*b);
    const uint4 q0 = __ldg(qp), q1 = __ldg(qp + 1);
    const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float s[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float4 xv[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) xv[c] = __ldg((const float4 *) (a.x + c*a.s_x_tok + 32*b) + i);
        float f0, f1, f2, f3;
        kg_i8x4_to_f4(w[i], f0, f1, f2, f3);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            s[c] = fmaf(f0, xv[c].x, s[c]); s[c] = fmaf(f1, xv[c].y, s[c]); s[c] = fmaf(f2, xv[c].z, s[c]); s[c] = fmaf(f3, xv[c].w, s[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float t = d * s[c];
#pragma unroll
        for (int o = 1; o < L; o <<= 1) t += __shfl_xor_sync(0xffffffff, t, o);
        float v = __ldg(xn + sub*s_xn + c*s_xn_tok + ie) * (1.0f / (1.0f + expf(-t)));
#pragma unroll
        for (int o = L; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) dst[c*s_dst_tok + ie] = scale * v;
    }
}

// 2 lanes per 32-weight block: 16 floats of x per lane and token stay in registers for the RPW indices a warp walks
template <int NW, int RPW, int MINB, int NC, bool PF>
static __global__ void __launch_bounds__(NW*32, MINB) hc_t2(const kg_args a, const float * xn, float * dst, const int n_embd,
        const int64_t s_xn, const int64_t s_xn_tok, const int64_t s_dst_tok, const float scale) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ll = lane & 15, sub = lane >> 4, b = ll >> 1, hb = ll & 1;
    float4 xv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 * xp = (const float4 *) (a.x + c*a.s_x_tok + 32*b + 16*hb);
#pragma unroll
        for (int i = 0; i < 4; ++i) xv[c][i] = __ldg(xp + i);
    }
    const bool up = lane & 8;
    const int st = 2*sub + (up ? 1 : 0); // stream this lane holds after the first exchange
#pragma unroll
    for (int it = 0; it < RPW; ++it) {
        const int ie = (blockIdx.x*NW + warp)*RPW + it;
        if (ie >= n_embd) break;
        float s[2][NC];
        uint4 q[2]; float d[2];
        auto ld = [&](const int h) {
            const char * rp = a.W + (int64_t) ((2*sub + h)*n_embd + ie)*a.row_stride;
            d[h] = __half2float(__ldg((const half *) rp + b));
            q[h] = __ldg((const uint4 *) (rp + 16 + 32*b + 16*hb));
        };
        if (PF) { ld(0); ld(1); }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (!PF) ld(h);
            const uint32_t w[4] = {q[h].x, q[h].y, q[h].z, q[h].w};
#pragma unroll
            for (int c = 0; c < NC; ++c) s[h][c] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float f0, f1, f2, f3;
                kg_i8x4_to_f4(w[i], f0, f1, f2, f3);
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
            float v = __ldg(xn + st*s_xn + c*s_xn_tok + ie) * (1.0f / (1.0f + expf(-t)));
#pragma unroll
            for (int o = 8; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) dst[c*s_dst_tok + ie] = scale * v;
        }
    }
}

static constexpr int N = 2048, NT = 8;
static char * W[NT]; static float * X, * XN, * D; static std::vector<float> ref;
template <typename F> static void run(const char * nm, int nc, bool isref, F f) {
    kg_args a = {}; a.x = X; a.row_stride = 272; a.nrows = 4*N; a.nb = 8; a.s_x_tok = 256;
    std::vector<float> o(N*nc);
    CK(cudaMemset(D, 0, N*4*4)); a.W = W[0]; f(a); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(o.data(), D, N*nc*4, cudaMemcpyDeviceToHost));
    if (isref) ref = o;
    double md = 0, mr = 0; for (int i = 0; i < N*nc; ++i) { md = std::max(md, (double) fabsf(o[i] - ref[i])); mr = std::max(mr, (double) fabsf(ref[i])); }
    double best = 1e9;
    for (int r = 0; r < 7; ++r) {
        CK(cudaDeviceSynchronize()); auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 400; ++i) { a.W = W[i % NT]; f(a); }
        CK(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/400);
    }
    printf("  NC%d %-22s %6.2f us  maxdiff %.1e of %.1f\n", nc, nm, best, md, mr);
}
#define ARGS X_, D, N, (int64_t) N, (int64_t) 4*N, (int64_t) N, 0.5f
template <int NC> static void all() {
    const float * X_ = XN;
    run("production NW4 M8", NC, true,  [&](const kg_args & a) { kepler_gemv_q8r_hc_pre<8, 4, 8, NC><<<N/4, 128>>>(a, ARGS); });
#define IC(NW, M) run("interchange NW" #NW " M" #M, NC, false, [&](const kg_args & a) { hc_ic<NW, M, NC><<<N/NW, NW*32>>>(a, ARGS); });
    IC(4, 8) IC(4, 6) IC(8, 4) IC(2, 16)
#define T2(NW, R, M, PF) run("t2 NW" #NW " R" #R " M" #M " pf" #PF, NC, false, [&](const kg_args & a) { hc_t2<NW, R, M, NC, PF><<<N/(NW*R), NW*32>>>(a, ARGS); });
    T2(4, 1, 8, 1) T2(4, 1, 6, 1) T2(4, 1, 4, 1) T2(4, 2, 6, 0) T2(4, 2, 6, 1) T2(4, 2, 4, 1) T2(4, 4, 4, 0) T2(4, 4, 4, 1) T2(4, 4, 6, 1) T2(4, 8, 4, 1) T2(8, 2, 3, 1) T2(8, 2, 2, 1)
}
int main() {
    std::vector<char> h(4*N*272); srand(1);
    for (int t = 0; t < NT; ++t) {
        for (int r = 0; r < 4*N; ++r) {
            char * p = h.data() + r*272;
            for (int b = 0; b < 8; ++b) ((uint16_t *) p)[b] = 0x0400 + rand() % 0x1000;
            for (int i = 16; i < 272; ++i) p[i] = (char) (rand() % 255 - 127);
        }
        CK(cudaMalloc(&W[t], h.size())); CK(cudaMemcpy(W[t], h.data(), h.size(), cudaMemcpyHostToDevice));
    }
    std::vector<float> x(4*4*N); for (auto & v : x) v = rand()/(float) RAND_MAX*2 - 1;
    CK(cudaMalloc(&X, 4096)); CK(cudaMemcpy(X, x.data(), 4096, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&XN, x.size()*4)); CK(cudaMemcpy(XN, x.data(), x.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&D, 4*N*4));
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("%s\n", p.name);
    all<1>(); all<2>(); all<3>(); all<4>();
}
