// Fused F16 router [2048 x 256] + top-8 softmax + shexp gate row, 1-4 tokens: production kernel vs a block that covers all of K
// with x in registers (one uint4 of weights per lane and row), the gate row in its own block and a top-8 round that
// exchanges values only. Question: 29 us per launch for 1 MB of weights - where does the time go?
// Build like bench/hcpre.cu. Run: CUDA_VISIBLE_DEVICES=<d> ./router2
#include "kepler-gemv.cu"
#include <vector>
#include <cstdio>
#include <cmath>
#include <chrono>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// EPI: 0 = old top-8 loop, 1 = value-only rounds
template <int NC, int RT, int MINB, int EPI>
static __global__ void __launch_bounds__(256, MINB) r2(const uint4 * W16, const float4 * x4, const int64_t sx4, float * y_tmp,
        float * wout, int32_t * ids, const float scale_val, unsigned * cnt, const float4 * w_shexp4, float * g_shexp) {
    constexpr int V = RT*NC, VP = kg_p2<V>::v;
    __shared__ float red[8][VP];
    __shared__ bool is_last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool gate = blockIdx.x*RT >= 256;
    float4 x0[NC], x1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { x0[c] = __ldg(x4 + c*sx4 + 2*tid); x1[c] = __ldg(x4 + c*sx4 + 2*tid + 1); }
    float acc[VP];
#pragma unroll
    for (int v = 0; v < VP; ++v) acc[v] = 0.0f;
    if (gate) {
        const float4 a = __ldg(w_shexp4 + 2*tid), b = __ldg(w_shexp4 + 2*tid + 1);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            acc[c] = fmaf(a.x, x0[c].x, fmaf(a.y, x0[c].y, fmaf(a.z, x0[c].z, a.w*x0[c].w)));
            acc[c] = fmaf(b.x, x1[c].x, fmaf(b.y, x1[c].y, fmaf(b.z, x1[c].z, fmaf(b.w, x1[c].w, acc[c]))));
        }
    } else {
        uint4 q[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) q[r] = __ldg(W16 + (size_t) (blockIdx.x*RT + r)*256 + tid);
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const float w0 = kgr_h2f((uint16_t) (q[r].x & 0xFFFFu)), w1 = kgr_h2f((uint16_t) (q[r].x >> 16));
            const float w2 = kgr_h2f((uint16_t) (q[r].y & 0xFFFFu)), w3 = kgr_h2f((uint16_t) (q[r].y >> 16));
            const float w4 = kgr_h2f((uint16_t) (q[r].z & 0xFFFFu)), w5 = kgr_h2f((uint16_t) (q[r].z >> 16));
            const float w6 = kgr_h2f((uint16_t) (q[r].w & 0xFFFFu)), w7 = kgr_h2f((uint16_t) (q[r].w >> 16));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float s = fmaf(w0, x0[c].x, fmaf(w1, x0[c].y, fmaf(w2, x0[c].z, w3*x0[c].w)));
                acc[r*NC + c] = fmaf(w4, x1[c].x, fmaf(w5, x1[c].y, fmaf(w6, x1[c].z, fmaf(w7, x1[c].w, s))));
            }
        }
    }
    int len = VP;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        if (len > 1) {
            const bool up = lane & o; const int h = len >> 1;
#pragma unroll
            for (int i = 0; i < 16; ++i) if (i < h) {
                const float snd = up ? acc[i] : acc[i + h], keep = up ? acc[i + h] : acc[i];
                acc[i] = keep + __shfl_xor_sync(0xffffffff, snd, o, 32);
            }
            len = h;
        } else acc[0] += __shfl_xor_sync(0xffffffff, acc[0], o, 32);
    }
    constexpr int SP = 32/VP;
    if (lane % SP == 0) red[warp][lane/SP] = acc[0];
    __syncthreads();
    if (tid < V) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += red[w][tid];
        const int r = tid / NC, c = tid % NC;
        if (!gate) y_tmp[c*256 + blockIdx.x*RT + r] = v;
        else if (r == 0) g_shexp[c] = 1.0f/(1.0f + expf(-v));
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) is_last = atomicAdd(cnt, 1u) == (unsigned) gridDim.x - 1u;
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (tid == 0) *cnt = 0u;
    if (warp < NC) {
        const float * lg = y_tmp + warp*256;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float val = lg[lane + 32*i]; v[i] = __isnanf(val) ? -FLT_MAX : val; }
        float zsel = 0.0f, zmax = 0.0f; int isel = 0;
        for (int k = 0; k < 8; ++k) {
            float bv; int be;
            if (EPI == 0) {
                bv = v[0]; be = lane;
#pragma unroll
                for (int i = 1; i < 8; ++i) if (v[i] > bv) { bv = v[i]; be = lane + 32*i; }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffff, bv, o); const int oe = __shfl_xor_sync(0xffffffff, be, o);
                    if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
                }
                if ((be & 31) == lane) v[be >> 5] = -INFINITY;
            } else {
                const float mv = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])), fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
                bv = mv;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) bv = fmaxf(bv, __shfl_xor_sync(0xffffffff, bv, o));
                // the owner is the lowest index holding the maximum: same choice as the exchange of (value, index) pairs
                int m = 8;
#pragma unroll
                for (int i = 7; i >= 0; --i) if (v[i] == bv) m = i;
                be = m*32 + lane;
                const unsigned own = __ballot_sync(0xffffffff, m < 8);
                if (own & (own - 1)) { // tie between lanes
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) be = min(be, __shfl_xor_sync(0xffffffff, be, o));
                } else be = __shfl_sync(0xffffffff, be, __ffs(own) - 1);
                if ((be & 31) == lane) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) if (i == be >> 5) v[i] = -INFINITY;
                }
            }
            if (k == 0) zmax = bv;
            if (lane == k) { zsel = bv; isel = be; }
        }
        const float ex = lane < 8 ? expf(zsel - zmax) : 0.0f;
        float es = ex;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) es += __shfl_xor_sync(0xffffffff, es, o);
        if (lane < 8) { wout[warp*8 + lane] = scale_val*(ex/es); ids[warp*256 + lane] = isel; }
    }
}

static constexpr int NT = 8;
static uint4 * W[NT]; static float4 * X, * WS; static float * Y, * WO, * G; static int32_t * ID; static unsigned * CNT;
static std::vector<float> rw, rg; static std::vector<int> ri;
template <typename F> static void run(const char * nm, int nc, bool isref, F f) {
    std::vector<float> w(8*nc), g(nc); std::vector<int> id(256*nc);
    int bad = 0; double md = 0;
    for (int t = 0; t < NT; ++t) {
        CK(cudaMemset(G, 0, 16)); f(W[t]); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(w.data(), WO, w.size()*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(g.data(), G, nc*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(id.data(), ID, id.size()*4, cudaMemcpyDeviceToHost));
        if (isref) { if (t == 0) { rw.clear(); rg.clear(); ri.clear(); } rw.insert(rw.end(), w.begin(), w.end()); rg.insert(rg.end(), g.begin(), g.end()); ri.insert(ri.end(), id.begin(), id.end()); }
        for (int c = 0; c < nc; ++c) {
            md = std::max(md, (double) fabsf(g[c] - rg[t*nc + c]));
            for (int k = 0; k < 8; ++k) { bad += id[c*256 + k] != ri[t*256*nc + c*256 + k]; md = std::max(md, (double) fabsf(w[c*8 + k] - rw[t*8*nc + c*8 + k])); }
        }
    }
    double best = 1e9;
    for (int r = 0; r < 7; ++r) {
        CK(cudaDeviceSynchronize()); auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 400; ++i) f(W[i % NT]);
        CK(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/400);
    }
    printf("  NC%d %-26s %6.2f us  ids off %d maxdiff %.1e\n", nc, nm, best, bad, md);
}
template <int NC> static void all() {
#define A(S) w, X, 512, Y, WO, ID, 1.0f, CNT, S, G
    run("production", NC, true, [&](const uint4 * w) { kepler_router_f16_topk8_kernel<NC, 8, 1><<<32, 256>>>(A(WS)); });
    run("production, no gate row", NC, false, [&](const uint4 * w) { kepler_router_f16_topk8_kernel<NC, 8, 1><<<32, 256>>>(A(nullptr)); });
#define R(RT, M, E) run("x in regs R" #RT " M" #M " epi" #E, NC, false, [&](const uint4 * w) { r2<NC, RT, M, E><<<256/RT + 1, 256>>>(A(WS)); });
    R(1, 6, 1) R(2, 4, 1) R(2, 6, 1) R(2, 8, 1) R(4, 4, 0) R(4, 4, 1) R(4, 6, 1) R(4, 2, 1)
    if constexpr (NC <= 4) { R(8, 2, 1) R(8, 4, 1) }
}
int main() {
    srand(1);
    auto rf = [] { return rand()/(float) RAND_MAX*2 - 1; };
    std::vector<uint16_t> h(2048*256); std::vector<float> x(4*2048), ws(2048);
    for (auto & v : x) v = rf(); for (auto & v : ws) v = rf()*0.05f;
    for (int t = 0; t < NT; ++t) {
        for (auto & v : h) v = (uint16_t) ((rand() & 0x8000) | (0x2000 + rand() % 0x0C00));
        CK(cudaMalloc(&W[t], h.size()*2)); CK(cudaMemcpy(W[t], h.data(), h.size()*2, cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&X, x.size()*4)); CK(cudaMemcpy(X, x.data(), x.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&WS, 8192)); CK(cudaMemcpy(WS, ws.data(), 8192, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&Y, 4096)); CK(cudaMalloc(&WO, 4096)); CK(cudaMalloc(&G, 4096)); CK(cudaMalloc(&ID, 4096)); CK(cudaMalloc(&CNT, 4)); CK(cudaMemset(CNT, 0, 4));
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("%s\n", p.name);
    all<1>(); all<2>(); all<3>(); all<4>();
}
