// iq4_xs MoE GLU: how cheap can the decode be? Blocks of 64 threads cover all of K = 2048 and keep x in registers (as bench/moepx.cu),
// decode variants: 0 production lookup, 1 the same with raw prmt (no hidden AND of __byte_perm), 2 texture fetch byte -> float2 (two weights at once),
// 3 shared-memory table byte -> float2. Weight loads: L = 0 __ldg, 1 ld.cg with immediate offsets.
// Build like bench/moeprod.cu.
#include "kepler-gemv.cu"
#include <vector>
#include <cstdio>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static constexpr int NE = 256, NU = 8, NL = 64, N = 256, NB = 8;

static __device__ __forceinline__ uint32_t prm(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }

static __device__ __forceinline__ void lookup_raw(const uint32_t q, uint32_t & t0, uint32_t & t1) {
    const uint32_t k = q & 0x77777777u, sel = ((q >> 1) & 0x44444444u) + 0x32103210u;
    const uint32_t kh = k >> 16, sh = sel >> 16;
    t0 = prm(prm(KG_IQ4NL_B0, KG_IQ4NL_B1, k),  prm(KG_IQ4NL_B2, KG_IQ4NL_B3, k),  sel);
    t1 = prm(prm(KG_IQ4NL_B0, KG_IQ4NL_B1, kh), prm(KG_IQ4NL_B2, KG_IQ4NL_B3, kh), sh);
}

template <int RP, int MINB, int D, int L>
static __global__ void __launch_bounds__(64, MINB) iq4_dec(const kg_args a, const cudaTextureObject_t tex, const float2 * tab) {
    constexpr int R = 2*RP;
    __shared__ float red[2][2][32];
    __shared__ float2 st[D == 3 ? 256 : 1];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ib = tid >> 3, s = tid & 7;
    const int tk = blockIdx.y / a.n_used, j = blockIdx.y % a.n_used, e = a.ids[tk*a.ids_s1 + j];
    const float4 * xp = (const float4 *) (a.x + tk*a.s_x_tok + ib*QK_K + 32*s);
    float * y = a.y + tk*a.s_y_tok + j*a.s_y_slot;
    if (D == 3) {
#pragma unroll
        for (int i = 0; i < 4; ++i) st[tid + 64*i] = __ldg(tab + tid + 64*i);
        __syncthreads();
    }
    float4 xv[8]; float sx = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = __ldg(xp + i);
    if (D < 2) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sx += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
        sx *= 32896.0f;
    }
    const int64_t step = (int64_t) gridDim.x*RP*a.row_stride;
    const char * wp = a.W + e*a.s_expert + (int64_t) blockIdx.x*RP*a.row_stride + ib*136;
    const int64_t d2 = a.W2 - a.W;
    int buf = 0;
    for (int row0 = blockIdx.x*RP; row0 < a.nrows; row0 += gridDim.x*RP, wp += step) {
        float acc[R]; uint2 hd[R], q0[R], q1[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const char * w = (r >= RP ? wp + d2 : wp) + (r % RP)*(NB*136);
            const uint2 * b = (const uint2 *) w, * c = (const uint2 *) (w + 16*s);
            hd[r] = __ldcg(b);
            if (L) { q0[r] = __ldcg(c + 1); q1[r] = __ldcg(c + 2); } else { q0[r] = __ldg(c + 1); q1[r] = __ldg(c + 2); }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t qq[4] = {q0[r].x, q0[r].y, q1[r].x, q1[r].y};
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float4 p = xv[w], q = xv[4 + w];
                if (D < 2) {
                    uint32_t t0, t1;
                    if (D == 0) kg_iq4nl_lookup_il<true>(qq[w], t0, t1); else lookup_raw(qq[w], t0, t1);
                    sum = fmaf(KG_B2F16(t0, 0), p.x, sum); sum = fmaf(KG_B2F16(t0, 1), q.x, sum);
                    sum = fmaf(KG_B2F16(t0, 2), p.y, sum); sum = fmaf(KG_B2F16(t0, 3), q.y, sum);
                    sum = fmaf(KG_B2F16(t1, 0), p.z, sum); sum = fmaf(KG_B2F16(t1, 1), q.z, sum);
                    sum = fmaf(KG_B2F16(t1, 2), p.w, sum); sum = fmaf(KG_B2F16(t1, 3), q.w, sum);
                } else {
                    const uint32_t u = qq[w];
                    float2 f[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t k = i == 3 ? u >> 24 : (u >> (8*i)) & 0xFF;
                        f[i] = D == 2 ? tex1Dfetch<float2>(tex, (int) k) : st[k];
                    }
                    sum = fmaf(f[0].x, p.x, sum); sum = fmaf(f[0].y, q.x, sum); sum = fmaf(f[1].x, p.y, sum); sum = fmaf(f[1].y, q.y, sum);
                    sum = fmaf(f[2].x, p.z, sum); sum = fmaf(f[2].y, q.z, sum); sum = fmaf(f[3].x, p.w, sum); sum = fmaf(f[3].y, q.w, sum);
                }
            }
            const int ls = ((hd[r].y >> (4*s)) & 0xF) | (((hd[r].x >> (16 + 2*s)) & 3) << 4);
            const float d = __half2float(__ushort_as_half((unsigned short) (hd[r].x & 0xFFFF))) * (float) (ls - 32);
            acc[r] = d * (D < 2 ? fmaf(65536.0f, sum, -sx) : sum);
        }
        int len = R;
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
        // recursive halving: lane bits 16, 8.. pick the row bits from the top
        if (lane % (32/R) == 0) red[buf][warp][lane/(32/R)] = acc[0];
        __syncthreads();
        if (tid < RP && row0 + tid < a.nrows)
            y[row0 + tid] = kg_swiglu(red[buf][0][RP + tid] + red[buf][1][RP + tid], red[buf][0][tid] + red[buf][1][tid]);
        buf ^= 1;
    }
}


// persistent: B blocks walk over the (channel, RP rows) items of all channels; x is loaded again only when the token changes
template <int RP, int MINB, bool PF>
static __global__ void __launch_bounds__(64, MINB) iq4_ps(const kg_args a, const int ntok) {
    constexpr int R = 2*RP;
    __shared__ float red[2][2][R];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ib = tid >> 3, s = tid & 7;
    const int per = (a.nrows + RP - 1)/RP, total = per*a.n_used*ntok, B = gridDim.x;
    const uint32_t esz = (uint32_t) a.s_expert, rs = (uint32_t) a.row_stride;
    const char * W[2] = {a.W + ib*136, a.W2 + ib*136};
    float4 xv[8]; float sx = 0.0f;
    uint2 hd[2][R], q0[2][R], q1[2][R];
    auto ld = [&](const int it, const int b) {
        const int ch = it / per, e = __ldg(a.ids + ch), row = (it - ch*per)*RP;
        const uint32_t off = e*esz + row*rs;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const char * w = W[r / RP] + (off + (r % RP)*(NB*136));
            const uint2 * c = (const uint2 *) (w + 16*s);
            hd[b][r] = __ldcg((const uint2 *) w); q0[b][r] = __ldg(c + 1); q1[b][r] = __ldg(c + 2);
        }
    };
    int cur = -1, buf = 0, it = blockIdx.x;
    if (PF && it < total) ld(it, 0);
    for (; it < total; it += B) {
        const int ch = it / per, tk = ch / a.n_used, row0 = (it - ch*per)*RP;
        if (PF) {
#pragma unroll
            for (int r = 0; r < R; ++r) { hd[1][r] = hd[0][r]; q0[1][r] = q0[0][r]; q1[1][r] = q1[0][r]; }
            if (it + B < total) ld(it + B, 0);
        } else ld(it, 1);
        if (tk != cur) {
            cur = tk; sx = 0.0f;
            const float4 * xp = (const float4 *) (a.x + tk*(int) a.s_x_tok + ib*QK_K + 32*s);
#pragma unroll
            for (int i = 0; i < 8; ++i) xv[i] = __ldg(xp + i);
#pragma unroll
            for (int i = 0; i < 8; ++i) sx += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
            sx *= 32896.0f;
        }
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t qq[4] = {q0[1][r].x, q0[1][r].y, q1[1][r].x, q1[1][r].y};
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float4 p = xv[w], q = xv[4 + w];
                uint32_t t0, t1; lookup_raw(qq[w], t0, t1);
                sum = fmaf(KG_B2F16(t0, 0), p.x, sum); sum = fmaf(KG_B2F16(t0, 1), q.x, sum);
                sum = fmaf(KG_B2F16(t0, 2), p.y, sum); sum = fmaf(KG_B2F16(t0, 3), q.y, sum);
                sum = fmaf(KG_B2F16(t1, 0), p.z, sum); sum = fmaf(KG_B2F16(t1, 1), q.z, sum);
                sum = fmaf(KG_B2F16(t1, 2), p.w, sum); sum = fmaf(KG_B2F16(t1, 3), q.w, sum);
            }
            const uint2 h = hd[1][r];
            const int ls = ((h.y >> (4*s)) & 0xF) | (((h.x >> (16 + 2*s)) & 3) << 4);
            acc[r] = __half2float(__ushort_as_half((unsigned short) (h.x & 0xFFFF))) * (float) (ls - 32) * fmaf(65536.0f, sum, -sx);
        }
        int len = R;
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
        if (lane % (32/R) == 0) red[buf][warp][lane/(32/R)] = acc[0];
        __syncthreads();
        if (tid < RP && row0 + tid < a.nrows)
            a.y[tk*(int) a.s_y_tok + (ch - tk*a.n_used)*(int) a.s_y_slot + row0 + tid] = kg_swiglu(red[buf][0][RP + tid] + red[buf][1][RP + tid], red[buf][0][tid] + red[buf][1][tid]);
        buf ^= 1;
    }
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
        static const int kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        std::vector<float2> ht(256); for (int i = 0; i < 256; ++i) ht[i] = {(float) kv[i & 15], (float) kv[i >> 4]};
        float2 * dt; CK(cudaMalloc(&dt, 2048)); CK(cudaMemcpy(dt, ht.data(), 2048, cudaMemcpyHostToDevice));
        cudaResourceDesc rd = {}; rd.resType = cudaResourceTypeLinear; rd.res.linear.devPtr = dt; rd.res.linear.desc = cudaCreateChannelDesc<float2>(); rd.res.linear.sizeInBytes = 2048;
        cudaTextureDesc td = {}; td.readMode = cudaReadModeElementType; cudaTextureObject_t tex; CK(cudaCreateTextureObject(&tex, &rd, &td, nullptr));
        const size_t rs = NB*136, esz = N*rs;
        auto mk = [&] { std::vector<uint8_t> h(esz*NE); for (auto & v : h) v = rand(); for (size_t o = 0; o < h.size(); o += 136) { h[o] = 0; h[o + 1] = 0x20; }
            char * d; CK(cudaMalloc(&d, h.size())); CK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice)); return d; };
        kg_args a{}; a.W = mk(); a.W2 = mk(); a.x = dx; a.y = dy; a.row_stride = rs; a.s_expert = esz; a.nrows = N; a.nb = NB;
        a.n_used = NU; a.ne11 = 2; a.ids_s0 = 1; a.ids_s1 = 8; a.s_x_tok = 2048; a.s_y_slot = N; a.s_y_tok = N*NU;
        const int YN = 2*N*NU; std::vector<float> ref(YN), out(YN);
        { kg_args b = a; b.ids = did; kepler_gemv_iq4_xs<4, 4, 4, true><<<dim3(N/8, 2*NU), 128, 0, s>>>(b); }
        CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(ref.data(), dy, YN*4, cudaMemcpyDeviceToHost));
        auto prod = [&](int nt) { return tgraph(s, [&](int i) { kg_args b = a; b.ids = did + i*16; b.ne11 = nt; kepler_gemv_iq4_xs<4, 4, 4, true><<<dim3(N/8, nt*NU), 128, 0, s>>>(b); }); };
        printf("  prod 1 / 2 tokens %6.1f / %6.1f us\n", prod(1), prod(2));
        auto T = [&](const char * nm, auto kern) {
            for (int gx : {8, 16, 32, 64}) {
                CK(cudaMemset(dy, 0, YN*4));
                { kg_args b = a; b.ids = did; kern<<<dim3(gx, 2*NU), 64, 0, s>>>(b, tex, dt); }
                CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(out.data(), dy, YN*4, cudaMemcpyDeviceToHost));
                double err = 0, mx = 0; for (int i = 0; i < YN; ++i) { err = fmax(err, fabs(out[i] - ref[i])); mx = fmax(mx, fabs(ref[i])); }
                float t[2]; for (int nt = 1; nt <= 2; ++nt) t[nt - 1] = tgraph(s, [&](int i) { kg_args b = a; b.ids = did + i*16; kern<<<dim3(gx, nt*NU), 64, 0, s>>>(b, tex, dt); });
                printf("  %-26s grid %2d: %6.1f / %6.1f us  err %.1e of %.1e\n", nm, gx, t[0], t[1], err, mx);
            } };
        T("raw prmt <1,8>", iq4_dec<1, 8, 1, 0>); T("raw prmt <1,12>", iq4_dec<1, 12, 1, 0>); T("raw prmt <2,10>", iq4_dec<2, 10, 1, 0>); T("raw prmt <2,16>", iq4_dec<2, 16, 1, 0>); T("raw prmt <4,8>", iq4_dec<4, 8, 1, 0>);
        auto P = [&](const char * nm, auto kern) {
            for (int B : {120, 180, 240, 480}) {
                CK(cudaMemset(dy, 0, YN*4));
                { kg_args b = a; b.ids = did; kern<<<B, 64, 0, s>>>(b, 2); }
                CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(out.data(), dy, YN*4, cudaMemcpyDeviceToHost));
                double err = 0; for (int i = 0; i < YN; ++i) err = fmax(err, fabs(out[i] - ref[i]));
                float t[2]; for (int nt = 1; nt <= 2; ++nt) t[nt - 1] = tgraph(s, [&](int i) { kg_args b = a; b.ids = did + i*16; kern<<<B, 64, 0, s>>>(b, nt); });
                printf("  persistent %-15s B %3d: %6.1f / %6.1f us  err %.1e\n", nm, B, t[0], t[1], err);
            } };
        P("<1,8>", iq4_ps<1, 8, false>); P("<1,8> PF", iq4_ps<1, 8, true>); P("<1,12>", iq4_ps<1, 12, false>);
        P("<2,8>", iq4_ps<2, 8, false>); P("<2,8> PF", iq4_ps<2, 8, true>); P("<2,16>", iq4_ps<2, 16, false>);
        P("<4,8>", iq4_ps<4, 8, false>);
    }
}
