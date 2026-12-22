// iq4_xs MoE GLU with persistent x: a block covers all of K = 2048 (64 lanes x 32 weights), keeps its x (and sum x) in
// registers for all rows it walks, and unpacks each weight once for NC tokens that share the expert.
// Question: what does a second token cost on a shared expert (dedup in the verify pass), and is NC = 1 any faster?
// Build like bench/moeprod.cu.
#include "kepler-gemv.cu"
#include <vector>
#include <cstdio>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static constexpr int NE = 256, NU = 8, NL = 64, N = 256, NB = 8;

// token c reads x + c*s_x_tok, writes y + e*s_y_slot + c*s_y_tok; ids = NU experts used by all NC tokens
template <int RP, int NC, bool PF>
static __device__ __forceinline__ void iq4_body(const kg_args & a, const int e, const char * const * xs, float * const * ys) {
    constexpr int R = 2*RP, V = R*NC, VP = kg_p2<V>::v, SP = 32/VP;
    __shared__ float red[2][2][VP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ib = tid >> 3, s = tid & 7;
    const char * W = a.W + e*a.s_expert, * W2 = a.W2 + e*a.s_expert;
    float4 xv[NC][8]; float sx[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 * xp = (const float4 *) ((const float *) xs[c] + ib*QK_K + 32*s);
        sx[c] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { xv[c][i] = __ldg(xp + i); sx[c] += (xv[c][i].x + xv[c][i].y) + (xv[c][i].z + xv[c][i].w); }
        sx[c] *= 32896.0f;
    }
    int buf = 0;
    for (int row0 = blockIdx.x*RP; row0 < a.nrows; row0 += gridDim.x*RP) {
        float acc[VP];
#pragma unroll
        for (int v = 0; v < VP; ++v) acc[v] = 0.0f;
        uint2 hd[R], q0[R], q1[R];
        auto ld = [&](const int r) {
            const char * w = (r >= RP ? W2 : W) + (int64_t) min(row0 + r % RP, a.nrows - 1)*a.row_stride + ib*136;
            const uint2 * b = (const uint2 *) w;
            hd[r] = __ldcg(b); q0[r] = __ldg(b + 1 + 2*s); q1[r] = __ldg(b + 2 + 2*s);
        };
        if (PF) {
#pragma unroll
            for (int r = 0; r < R; ++r) ld(r);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!PF) ld(r);
            const uint32_t qq[4] = {q0[r].x, q0[r].y, q1[r].x, q1[r].y};
            float sum[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) sum[c] = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t t0, t1; kg_iq4nl_lookup_il<true>(qq[w], t0, t1);
                const float f[8] = {KG_B2F16(t0, 0), KG_B2F16(t0, 1), KG_B2F16(t0, 2), KG_B2F16(t0, 3), KG_B2F16(t1, 0), KG_B2F16(t1, 1), KG_B2F16(t1, 2), KG_B2F16(t1, 3)};
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float4 p = xv[c][w], q = xv[c][4 + w];
                    sum[c] = fmaf(f[0], p.x, sum[c]); sum[c] = fmaf(f[1], q.x, sum[c]); sum[c] = fmaf(f[2], p.y, sum[c]); sum[c] = fmaf(f[3], q.y, sum[c]);
                    sum[c] = fmaf(f[4], p.z, sum[c]); sum[c] = fmaf(f[5], q.z, sum[c]); sum[c] = fmaf(f[6], p.w, sum[c]); sum[c] = fmaf(f[7], q.w, sum[c]);
                }
            }
            const int ls = ((hd[r].y >> (4*s)) & 0xF) | (((hd[r].x >> (16 + 2*s)) & 3) << 4);
            const float d = __half2float(__ushort_as_half((unsigned short) (hd[r].x & 0xFFFF))) * (float) (ls - 32);
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[r*NC + c] = d * fmaf(65536.0f, sum[c], -sx[c]);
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
        if (lane % SP == 0) red[buf][warp][lane/SP] = acc[0];
        __syncthreads();
        if (tid < RP*NC) {
            const int rr = tid / NC, c = tid % NC;
            if (row0 + rr < a.nrows)
                (c ? ys[NC - 1] : ys[0])[row0 + rr] = kg_swiglu(red[buf][0][RP*NC + tid] + red[buf][1][RP*NC + tid], red[buf][0][tid] + red[buf][1][tid]);
        }
        buf ^= 1;
    }
}

template <int RP, int NC, int MINB, bool PF>
static __global__ void __launch_bounds__(64, MINB) iq4_px(const kg_args a) {
    const char * xs[NC]; float * ys[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { xs[c] = (const char *) (a.x + c*a.s_x_tok); ys[c] = a.y + blockIdx.y*a.s_y_slot + c*a.s_y_tok; }
    iq4_body<RP, NC, PF>(a, a.ids[blockIdx.y], xs, ys);
}

// two tokens with their own expert lists, grid.y = 2*NU: token 0 blocks take a shared expert for both, token 1 blocks skip it
template <int RP, int MINB>
static __global__ void __launch_bounds__(64, MINB) iq4_dd(const kg_args a) {
    const int t = blockIdx.y / a.n_used, j = blockIdx.y % a.n_used, e = a.ids[t*a.ids_s1 + j];
    int o = -1;
    for (int k = 0; k < a.n_used; ++k) if (__ldg(a.ids + (1 - t)*a.ids_s1 + k) == e) o = k;
    if (t == 1 && o >= 0) return;
    const char * xs[2] = {(const char *) (a.x + t*a.s_x_tok), (const char *) (a.x + a.s_x_tok)};
    float * ys[2] = {a.y + t*a.s_y_tok + j*a.s_y_slot, a.y + a.s_y_tok + o*a.s_y_slot};
    if (o >= 0) iq4_body<RP, 2, false>(a, e, xs, ys); else iq4_body<RP, 1, false>(a, e, xs, ys);
}

// the same as two launches: experts of one token only (grid.y = 2*NU), then the shared ones (grid.y = NU)
template <int RP, int NC, int MINB>
static __global__ void __launch_bounds__(64, MINB) iq4_ds(const kg_args a) {
    const int t = blockIdx.y / a.n_used, j = blockIdx.y % a.n_used, e = a.ids[t*a.ids_s1 + j];
    int o = -1;
    for (int k = 0; k < a.n_used; ++k) if (__ldg(a.ids + (1 - t)*a.ids_s1 + k) == e) o = k;
    if ((o >= 0) != (NC == 2)) return;
    const char * xs[NC]; float * ys[NC];
    xs[0] = (const char *) (a.x + t*a.s_x_tok); ys[0] = a.y + t*a.s_y_tok + j*a.s_y_slot;
    if (NC == 2) { xs[NC - 1] = (const char *) (a.x + a.s_x_tok); ys[NC - 1] = a.y + a.s_y_tok + o*a.s_y_slot; }
    iq4_body<RP, NC, false>(a, e, xs, ys);
}

template <typename F> static float tgraph(cudaStream_t s, F launch) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int rep = 0; rep < 4; ++rep) for (int i = 0; i < NL; ++i) launch(i);
    CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
    float best = 1e9f;
    for (int r = 0; r < 5; ++r) { cudaEventRecord(a, s); cudaGraphLaunch(ge, s); cudaEventRecord(b, s); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); best = fminf(best, ms); }
    CK(cudaGetLastError()); cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    return 1000.0f*best/(4*NL);
}

int main() {
    int nd; CK(cudaGetDeviceCount(&nd));
    for (int dev = 0; dev < nd; ++dev) {
        CK(cudaSetDevice(dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev)); cudaStream_t s; CK(cudaStreamCreate(&s));
        printf("== dev %d %s\n", dev, pr.name); srand(1 + dev);
        std::vector<int> hid(NL*16); for (auto & v : hid) v = rand() % NE;
        int * did; CK(cudaMalloc(&did, hid.size()*4)); CK(cudaMemcpy(did, hid.data(), hid.size()*4, cudaMemcpyHostToDevice));
        std::vector<float> hx(4096); for (auto & v : hx) v = rand()/(float) RAND_MAX - 0.5f;
        float * dx, * dy; CK(cudaMalloc(&dx, 16384)); CK(cudaMalloc(&dy, 1 << 20)); CK(cudaMemcpy(dx, hx.data(), 16384, cudaMemcpyHostToDevice));
        const size_t rs = NB*136, esz = N*rs;
        auto mk = [&] { std::vector<uint8_t> h(esz*NE); for (auto & v : h) v = rand(); for (size_t o = 0; o < h.size(); o += 136) { h[o] = 0; h[o + 1] = 0x20; }
            char * d; CK(cudaMalloc(&d, h.size())); CK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice)); return d; };
        kg_args a{}; a.W = mk(); a.W2 = mk(); a.x = dx; a.y = dy; a.row_stride = rs; a.s_expert = esz; a.nrows = N; a.nb = NB;
        a.n_used = NU; a.ne11 = 1; a.ids_s0 = 1; a.ids_s1 = 0; a.s_x_tok = 2048; a.s_y_slot = N; a.s_y_tok = N*NU;
        const int YN = 2*N*NU; std::vector<float> ref(YN), out(YN);
        kepler_gemv_iq4_xs<4, 4, 4, true><<<dim3(N/8, 2*NU), 128, 0, s>>>([&] { kg_args b = a; b.ids = did; return b; }());
        CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(ref.data(), dy, YN*4, cudaMemcpyDeviceToHost));
        auto prod = [&](int nt) { return tgraph(s, [&](int i) { kg_args b = a; b.ids = did + i*16; b.ids_s1 = 8; kepler_gemv_iq4_xs<4, 4, 4, true><<<dim3(N/8, nt*NU), 128, 0, s>>>(b); }); };
        printf("  prod 1 token  %6.1f us\n  prod 2 tokens %6.1f us (16 channels)\n", prod(1), prod(2));
        auto px = [&](const char * nm, auto kern, int nc) {
            CK(cudaMemset(dy, 0, YN*4));
            for (int gx : {15, 32, 64, 128}) {
                { kg_args b = a; b.ids = did; kern<<<dim3(gx, NU), 64, 0, s>>>(b); }
                CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(out.data(), dy, YN*4, cudaMemcpyDeviceToHost));
                double err = 0, mx = 0; for (int i = 0; i < nc*N*NU; ++i) { err = fmax(err, fabs(out[i] - ref[i])); mx = fmax(mx, fabs(ref[i])); }
                printf("  px %-22s NC=%d grid %2d: %6.1f us  err %.1e of %.1e\n", nm, nc, gx, tgraph(s, [&](int i) { kg_args b = a; b.ids = did + i*16; kern<<<dim3(gx, NU), 64, 0, s>>>(b); }), err, mx);
            } };
        px("<2,1,8>",    iq4_px<2, 1, 8, false>, 1);
        px("<2,2,6>",    iq4_px<2, 2, 6, false>, 2);
        for (int nsh : {0, 2, 3, 4, 8}) {
            std::vector<int> h2(NL*16);
            for (int l = 0; l < NL; ++l) {
                std::vector<int> p(NE); for (int i = 0; i < NE; ++i) p[i] = i;
                for (int i = 0; i < 16; ++i) std::swap(p[i], p[i + rand() % (NE - i)]);
                for (int i = 0; i < 8; ++i) { h2[l*16 + i] = p[i]; h2[l*16 + 8 + (i*3 + 1) % 8] = i < nsh ? p[i] : p[8 + i]; }
            }
            CK(cudaMemcpy(did, h2.data(), h2.size()*4, cudaMemcpyHostToDevice));
            auto args = [&](int i) { kg_args b = a; b.ids = did + i*16; b.ids_s1 = 8; b.ne11 = 2; return b; };
            CK(cudaMemset(dy, 0, YN*4)); kepler_gemv_iq4_xs<4, 4, 4, true><<<dim3(N/8, 2*NU), 128, 0, s>>>(args(0));
            CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(ref.data(), dy, YN*4, cudaMemcpyDeviceToHost));
            printf("  %d of 8 shared: prod %6.1f us\n", nsh, tgraph(s, [&](int i) { kepler_gemv_iq4_xs<4, 4, 4, true><<<dim3(N/8, 2*NU), 128, 0, s>>>(args(i)); }));
            auto dd = [&](const char * nm, auto kern) { for (int gx : {32, 64}) {
                CK(cudaMemset(dy, 0, YN*4)); kern<<<dim3(gx, 2*NU), 64, 0, s>>>(args(0));
                CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(out.data(), dy, YN*4, cudaMemcpyDeviceToHost));
                double err = 0; for (int i = 0; i < YN; ++i) err = fmax(err, fabs(out[i] - ref[i]));
                printf("    dd %-6s grid %3d: %6.1f us  err %.1e\n", nm, gx, tgraph(s, [&](int i) { kern<<<dim3(gx, 2*NU), 64, 0, s>>>(args(i)); }), err);
            } };
dd("<2,6>", iq4_dd<2, 6>);
            for (int g1 : {15, 32, 64, 128}) for (int g2 : {15, 64}) {
                auto two = [&](int i) { iq4_ds<2, 1, 8><<<dim3(g1, 2*NU), 64, 0, s>>>(args(i)); iq4_ds<2, 2, 6><<<dim3(g2, NU), 64, 0, s>>>(args(i)); };
                CK(cudaMemset(dy, 0, YN*4)); two(0); CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(out.data(), dy, YN*4, cudaMemcpyDeviceToHost));
                double err = 0; for (int i = 0; i < YN; ++i) err = fmax(err, fabs(out[i] - ref[i]));
                const float t1 = tgraph(s, [&](int i) { iq4_ds<2, 1, 8><<<dim3(g1, 2*NU), 64, 0, s>>>(args(i)); });
                printf("    ds %3d + %2d: %6.1f us (singles alone %5.1f)  err %.1e\n", g1, g2, tgraph(s, two), t1, err);
            }
        }
    }
}
