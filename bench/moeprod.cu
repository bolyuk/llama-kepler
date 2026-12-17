// Production Kepler MoE GEMVs on the real tensor-split shapes (per card: gate/up [2048 x 256] x 8 experts as one GLU
// launch, down [256 x 2048] x 8) vs the same loads without the arithmetic vs a plain read of the same bytes.
// Answers PLAN "GEMV load-latency hypothesis": is the expert GEMV bound by load latency or by instruction issue?
// Build (rig): nvcc -O3 -std=c++17 -arch=sm_35 -gencode arch=compute_37,code=sm_37 -gencode arch=compute_35,code=sm_35
//   -I ggml/include -I ggml/src -I ggml/src/ggml-cuda bench/moeprod.cu -L build-rig/bin -lggml-cuda -lggml-base -o moeprod
#include "kepler-gemv.cu"
#include <vector>
#include <cstdio>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static constexpr int NE = 256, NU = 8, NL = 64; // experts, used, launches per graph (distinct id sets)

// iq4_xs GLU, production indexing and loads (kepler_gemv_iq4_xs<R, NW, MINB, true>), arithmetic replaced by XORs
template <int R, int NW, int MINB>
static __global__ void __launch_bounds__(NW*32, MINB) iq4_glu_loads(const kg_args a) {
    constexpr int RH = R/2;
    const char * W; const float * x; float * y; const char * W2 = nullptr;
    kg_channel(a, W, x, y, &W2);
    const int nrows = a.nrows, nb = a.nb, lane = threadIdx.x & 31, row0 = (blockIdx.x*NW + threadIdx.x/32) * RH;
    if (row0 >= nrows) return;
    const int sub = lane >> 3, s = lane & 7;
    uint32_t acc = 0; float fx = 0.0f;
    for (int ib = sub; ib < nb; ib += 4) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + kg_rsel<true, R>(r), nrows - 1);
            const uint2 * b = (const uint2 *) (kg_wsel<true, R>(W, W2, r) + row*a.row_stride + (int64_t) ib*136);
            const uint2 hd = __ldcg(b), q0 = __ldg(b + 1 + 2*s), q1 = __ldg(b + 2 + 2*s);
            acc ^= hd.x ^ hd.y ^ q0.x ^ q0.y ^ q1.x ^ q1.y;
        }
        const float4 * xp = (const float4 *) (x + ib*QK_K + 32*s);
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float4 v = __ldg(xp + i); fx += v.x + v.w; }
    }
    if (acc == 0x12345678u && fx == 1.2345f) y[row0] = 1.0f;
}

static __global__ void k_read(const uint4 * p, const int * ids, size_t esz16, float * out) {
    const uint4 * e = p + (size_t) ids[blockIdx.y]*esz16;
    uint32_t s = 0;
    for (size_t i = blockIdx.x*(size_t) blockDim.x + threadIdx.x; i < esz16; i += (size_t) gridDim.x*blockDim.x) {
        const uint4 v = __ldg(e + i); s ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (s == 0x12345u) out[0] = s;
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
    CK(cudaGetLastError());
    return 1000.0f*best/(4*NL);
}

int main() {
    int ndev; CK(cudaGetDeviceCount(&ndev));
    for (int dev = 0; dev < ndev; ++dev) {
        CK(cudaSetDevice(dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev));
        cudaStream_t s; CK(cudaStreamCreate(&s));
        // ids: NL distinct sets of 8 experts
        std::vector<int> hid(NL*NU); srand(1 + dev);
        for (auto & v : hid) v = rand() % NE;
        int * did; CK(cudaMalloc(&did, hid.size()*4)); CK(cudaMemcpy(did, hid.data(), hid.size()*4, cudaMemcpyHostToDevice));
        float * dx, * dy; CK(cudaMalloc(&dx, 2048*4*4)); CK(cudaMalloc(&dy, 1 << 22));
        std::vector<float> hx(2048*4); for (auto & v : hx) v = (rand() / (float) RAND_MAX) - 0.5f;
        CK(cudaMemcpy(dx, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
        auto mkw = [&](size_t esz, uint16_t dbits, int bsz, int doff) {
            std::vector<uint8_t> h(esz*NE); for (auto & v : h) v = rand();
            for (size_t o = doff; o + 2 <= h.size(); o += bsz) { h[o] = dbits & 0xFF; h[o + 1] = dbits >> 8; } // sane fp16 d
            char * d; CK(cudaMalloc(&d, h.size())); CK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice)); return d; };
        kg_args a{}; a.n_used = NU; a.ne11 = 1; a.ids_s0 = 1; a.ids_s1 = NU;
        printf("== dev %d %s (cc %d.%d)\n", dev, pr.name, pr.major, pr.minor);

        // gate/up iq4_xs: K = 2048 (nb 8 x 136 B), 256 rows per expert per card, two tensors
        {
            const int N = 256, nb = 8; const size_t rs = nb*136, esz = (size_t) N*rs;
            char * up = mkw(esz, 0x2000, 136, 0), * gate = mkw(esz, 0x2000, 136, 0);
            a.W = up; a.W2 = gate; a.x = dx; a.y = dy; a.row_stride = rs; a.s_expert = esz; a.nrows = N; a.nb = nb;
            a.s_x_slot = 0; a.s_x_tok = 0; a.s_y_slot = N; a.s_y_tok = 0;
            const double mb = 2.0*NU*esz/1e6;
            auto run = [&](const char * nm, auto kern, int NW, int RH) {
                const float t = tgraph(s, [&](int i) { kg_args b = a; b.ids = did + i*NU; kern<<<dim3((N + NW*RH - 1)/(NW*RH), NU), NW*32, 0, s>>>(b); });
                printf("  iq4_xs GLU %-34s %6.1f us %5.0f GB/s\n", nm, t, mb*1e3/t); };
            run("prod <4,4,4>", kepler_gemv_iq4_xs<4, 4, 4, true>, 4, 2);
            run("loads only <4,4,4>", iq4_glu_loads<4, 4, 4>, 4, 2);
            run("prod <4,2,8>", kepler_gemv_iq4_xs<4, 2, 8, true>, 2, 2);
            run("prod <8,4,4>", kepler_gemv_iq4_xs<8, 4, 4, true>, 4, 4);
            run("prod <4,8,2>", kepler_gemv_iq4_xs<4, 8, 2, true>, 8, 2);
            run("loads only <8,4,4>", iq4_glu_loads<8, 4, 4>, 4, 4);
            float tr = 1e9f;
            for (int gx : {8, 16, 32, 64}) tr = fminf(tr, tgraph(s, [&](int i) {
                k_read<<<dim3(gx, NU), 256, 0, s>>>((const uint4 *) up, did + i*NU, esz/16, dy);
                k_read<<<dim3(gx, NU), 256, 0, s>>>((const uint4 *) gate, did + i*NU, esz/16, dy); }));
            printf("  iq4_xs GLU %-34s %6.1f us %5.0f GB/s  (%.2f MB)\n", "plain read (2 launches)", tr, mb*1e3/tr, mb);
            CK(cudaFree(up)); CK(cudaFree(gate));
        }
        // gate/up q4_K GLU and down q4_K narrow (K = 256 per card)
        {
            const int N = 256, nb = 8; const size_t rs = nb*144, esz = (size_t) N*rs;
            char * up = mkw(esz, 0x2000, 144, 0), * gate = mkw(esz, 0x2000, 144, 0);
            a.W = up; a.W2 = gate; a.row_stride = rs; a.s_expert = esz; a.nrows = N; a.nb = nb; a.s_y_slot = N;
            const double mb = 2.0*NU*esz/1e6;
            auto run = [&](const char * nm, auto kern, int NW, int R) {
                const float t = tgraph(s, [&](int i) { kg_args b = a; b.ids = did + i*NU; kern<<<dim3(((N + R/2 - 1)/(R/2) + NW - 1)/NW, NU), NW*32, 0, s>>>(b); });
                printf("  q4_K GLU   %-34s %6.1f us %5.0f GB/s\n", nm, t, mb*1e3/t); };
            run("prod <4,2,10> (K40m cfg)", kepler_gemv_q45_K<false, 4, 2, 10, 4, true>, 2, 4);
            run("prod <4,8,2> (K40c cfg)", kepler_gemv_q45_K<false, 4, 8, 2, 4, true>, 8, 4);
            CK(cudaFree(up)); CK(cudaFree(gate));
        }
        {
            const int N = 2048, nb = 1; const size_t rs = nb*144, esz = (size_t) N*rs;
            char * dn = mkw(esz, 0x2000, 144, 0);
            a.W = dn; a.W2 = nullptr; a.row_stride = rs; a.s_expert = esz; a.nrows = N; a.nb = nb; a.s_y_slot = N;
            const double mb = 1.0*NU*esz/1e6;
            auto run = [&](const char * nm, auto kern, int NW, int R) {
                const float t = tgraph(s, [&](int i) { kg_args b = a; b.ids = did + i*NU; kern<<<dim3(((N + 4*R - 1)/(4*R) + NW - 1)/NW, NU), NW*32, 0, s>>>(b); });
                printf("  q4_K down  %-34s %6.1f us %5.0f GB/s\n", nm, t, mb*1e3/t); };
            run("prod narrow <4,2,10> (K40m cfg)", kepler_gemv_q45_K<false, 4, 2, 10, 1, false>, 2, 4);
            run("prod narrow <4,8,2> (K40c cfg)", kepler_gemv_q45_K<false, 4, 8, 2, 1, false>, 8, 4);
            run("prod narrow <8,4,4>", kepler_gemv_q45_K<false, 8, 4, 4, 1, false>, 4, 8);
            run("prod narrow <2,8,4>", kepler_gemv_q45_K<false, 2, 8, 4, 1, false>, 8, 2);
            float tr = 1e9f;
            for (int gx : {8, 16, 32, 64}) tr = fminf(tr, tgraph(s, [&](int i) { k_read<<<dim3(gx, NU), 256, 0, s>>>((const uint4 *) dn, did + i*NU, esz/16, dy); }));
            printf("  q4_K down  %-34s %6.1f us %5.0f GB/s  (%.2f MB)\n", "plain read", tr, mb*1e3/tr, mb);
            CK(cudaFree(dn));
        }
    }
    return 0;
}
