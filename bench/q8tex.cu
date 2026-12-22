// Dense q8r GEMV (kepler_gemv_q8r_t2 without GLU / fused extras) with three weight paths:
//   M = 0 production: LDG.128 + PRMT/FADD decode; M = 1 tex1Dfetch<float4>, normalized char4 (c/127, scale * 127);
//   M = 2 loads only: same LDG.128, weights xor-ed instead of decoded and multiplied (upper bound for any faster decode).
//   M = 3 dense_i8: M = 0 without block scales, rows of K bytes, one f32 scale per row applied after the reduction.
//   M = 4 q8r layout unchanged, but the 16 block scales of each 512 weights are equal: a warp reads one and applies it to its sums.
//   M = 5 lossless: M = 0 with the f16 scales of 8 rows side by side in a table (W2), one LDG.128 per lane instead of 8 LDG.16.
// Build like bench/moeprod.cu.
#include "kepler-gemv.cu"
#include <vector>
#include <cstdio>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

template <int NW, int RPW, int MINB, int NC, int M>
static __global__ void __launch_bounds__(NW*32, MINB) q8t(const kg_args a, const cudaTextureObject_t T) {
    constexpr int V = RPW*NC, VP = kg_p2<V>::v, RB = 2, SP = 32/VP;
    __shared__ float red[2][NW][VP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, sub = tid & 1, b = tid >> 1;
    const int nb = a.nb, nrows = a.nrows; const int64_t rs = a.row_stride, qoff = (M == 3 ? 0 : 2*nb) + 32*b + 16*sub;
    float4 xv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) xv[c][i] = __ldg((const float4 *) (a.x + c*a.s_x_tok + 32*b + 16*sub) + i);
    const int ngroups = (nrows + RPW - 1)/RPW;
    int buf = 0;
    for (int g = blockIdx.x; g < ngroups; g += gridDim.x) {
        const int row0 = g*RPW;
        float acc[VP];
#pragma unroll
        for (int v = 0; v < VP; ++v) acc[v] = 0.0f;
        uint4 ds[RPW/8 > 0 ? RPW/8 : 1];
        if (M == 5)
#pragma unroll
            for (int k = 0; k < RPW/8; ++k) ds[k] = __ldg((const uint4 *) a.W2 + (int64_t) (row0/8 + k)*nb + b);
#pragma unroll
        for (int r = 0; r < RPW; r += RB) {
            uint4 q[RB]; float4 f[RB][4]; float d[RB];
#pragma unroll
            for (int j = 0; j < RB; ++j) {
                const int64_t off = (int64_t) min(row0 + r + j, nrows - 1)*rs;
                if (M == 5) { const uint4 & u = ds[(r + j)/8]; const int k = (r + j) & 7; const uint32_t w = k < 2 ? u.x : k < 4 ? u.y : k < 6 ? u.z : u.w;
                    d[j] = __half2float(__ushort_as_half((unsigned short) ((k & 1) ? w >> 16 : w & 0xFFFF))); }
                else d[j] = M >= 3 ? 1.0f : __half2float(__ldg((const half *) (a.W + off) + b));
                if (M == 1) {
                    const int t = (int) ((off + qoff) >> 2);
#pragma unroll
                    for (int i = 0; i < 4; ++i) f[j][i] = tex1Dfetch<float4>(T, t + i);
                    d[j] *= 127.0f;
                } else q[j] = __ldg((const uint4 *) (a.W + off + qoff));
            }
#pragma unroll
            for (int j = 0; j < RB; ++j) {
                float s[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) s[c] = 0.0f;
                if (M == 2) {
#pragma unroll
                    for (int c = 0; c < NC; ++c) s[c] = __uint_as_float(((q[j].x ^ q[j].y ^ q[j].z ^ q[j].w) & 0x007FFFFFu) | 0x3F800000u)*xv[c][0].x;
                } else {
                    const uint32_t ws[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float f0, f1, f2, f3;
                        if (M == 1) { f0 = f[j][i].x; f1 = f[j][i].y; f2 = f[j][i].z; f3 = f[j][i].w; } else kg_i8x4_to_f4(ws[i], f0, f1, f2, f3);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            s[c] = fmaf(f0, xv[c][i].x, s[c]); s[c] = fmaf(f1, xv[c][i].y, s[c]);
                            s[c] = fmaf(f2, xv[c][i].z, s[c]); s[c] = fmaf(f3, xv[c][i].w, s[c]);
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[(r + j)*NC + c] = M == 3 || M == 4 ? s[c] : d[j]*s[c];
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
        if (M == 4 && lane % SP == 0 && lane/SP < V) acc[0] *= __half2float(__ldg((const half *) (a.W + (int64_t) min(row0 + lane/SP/NC, nrows - 1)*rs) + 16*warp));
        if (lane % SP == 0) red[buf][warp][lane/SP] = acc[0];
        __syncthreads();
        if (tid < V && row0 + tid/NC < nrows) {
            float u = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) u += red[buf][w][tid];
            if (M == 3) u *= __ldg((const float *) a.W2 + row0 + tid/NC);
            a.y[(tid % NC)*a.s_y_tok + row0 + tid/NC] = u;
        }
        buf ^= 1;
    }
}

static int nsm; static char * tab;
template <int NW, int RPW, int MINB, int NC, int M>
static double go(const kg_args & a, cudaTextureObject_t T, std::vector<float> & out) {
    static const int occ = getenv("OCC") ? atoi(getenv("OCC")) : 0; // blocks per SMX (default MINB)
    const int grid = std::min((a.nrows + RPW - 1)/RPW, nsm*(occ ? occ : MINB));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float best = 1e9f;
    for (int rep = 0; rep < 6; ++rep) {
        cudaEventRecord(e0); for (int i = 0; i < 50; ++i) q8t<NW, RPW, MINB, NC, M><<<grid, NW*32>>>(a, T);
        cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); best = fminf(best, ms);
    }
    CK(cudaGetLastError()); out.resize(2*8192); CK(cudaMemcpy(out.data(), a.y, out.size()*4, cudaMemcpyDeviceToHost));
    return 1000.0*best/50;
}
template <int NW, int RPW, int MINB, int NC>
static void cmp(const kg_args & a, cudaTextureObject_t T) {
    std::vector<float> y0, y1, y2;
    const double t0 = go<NW, RPW, MINB, NC, 0>(a, T, y0), t1 = go<NW, RPW, MINB, NC, 1>(a, T, y1), t2 = go<NW, RPW, MINB, NC, 2>(a, T, y2);
    kg_args i8 = a; i8.row_stride = 32*a.nb; std::vector<float> y3; const double t3 = go<NW, RPW, MINB, NC, 3>(i8, T, y3), t4 = go<NW, RPW, MINB, NC, 4>(a, T, y3);
    double t5 = 0, e5 = 0;
    if constexpr (RPW % 8 == 0) { kg_args a5 = a; a5.W2 = tab; std::vector<float> y5; t5 = go<NW, RPW, MINB, NC, 5>(a5, T, y5);
        for (int c = 0; c < NC; ++c) for (int r = 0; r < a.nrows; ++r) e5 = fmax(e5, fabs(y0[c*a.s_y_tok + r] - y5[c*a.s_y_tok + r])); }
    double err = 0, mx = 0;
    for (int c = 0; c < NC; ++c) for (int r = 0; r < a.nrows; ++r) { const int i = c*a.s_y_tok + r; err = fmax(err, fabs(y0[i] - y1[i])); mx = fmax(mx, fabs(y0[i])); }
    const double mb = (double) a.nrows*a.row_stride;
    printf("  [%d x %d] NC=%d <%d,%2d,%d>: ldg %6.1f us (%5.1f GB/s)  tex %6.1f (%+5.1f %%)  loads only %6.1f (%+5.1f %%)  dense_i8 row %6.1f (%+5.1f %%)  per 512 %6.1f (%+5.1f %%)  scale table %6.1f (%+5.1f %%) diff %.0e  tex rel err %.1e\n",
        a.nrows, a.nb*32, NC, NW, RPW, MINB, t0, mb/t0/1e3, t1, 100*(t0/t1 - 1), t2, 100*(t0/t2 - 1), t3, 100*(t0/t3 - 1), t4, 100*(t0/t4 - 1), t5, t5 > 0 ? 100*(t0/t5 - 1) : 0.0, e5, err/mx);
}
int main() {
    int nd; CK(cudaGetDeviceCount(&nd));
    for (int dev = 0; dev < nd; ++dev) {
        CK(cudaSetDevice(dev)); cudaDeviceProp p; cudaGetDeviceProperties(&p, dev); nsm = p.multiProcessorCount; srand(1);
        printf("== dev %d %s, %d SMX\n", dev, p.name, nsm);
        auto shape = [&](const int nrows, const int K, auto f) {
            const int nb = K/32; const int64_t rs = 34*nb; std::vector<uint8_t> h(rs*nrows);
            for (int r = 0; r < nrows; ++r) for (int64_t i = 0; i < rs; ++i)
                h[r*rs + i] = i < 2*nb ? ((i & 1) ? 0x14 : rand()) : (uint8_t) (int8_t) (rand() % 255 - 127);
            std::vector<float> x(2*K); for (auto & v : x) v = rand()/(float) RAND_MAX - 0.5f;
            char * dW; float * dx, * dy; CK(cudaMalloc(&dW, h.size())); CK(cudaMalloc(&dx, x.size()*4)); CK(cudaMalloc(&dy, 2*8192*4));
            CK(cudaMemcpy(dW, h.data(), h.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, x.data(), x.size()*4, cudaMemcpyHostToDevice));
            std::vector<uint16_t> dt((size_t) (nrows + 7)/8*nb*8);
            for (int r = 0; r < nrows; ++r) for (int b = 0; b < nb; ++b) dt[((size_t) (r/8)*nb + b)*8 + r % 8] = ((const uint16_t *) &h[r*rs])[b];
            CK(cudaMalloc(&tab, dt.size()*2)); CK(cudaMemcpy(tab, dt.data(), dt.size()*2, cudaMemcpyHostToDevice));
            cudaResourceDesc rd = {}; rd.resType = cudaResourceTypeLinear; rd.res.linear.devPtr = dW; rd.res.linear.desc = cudaCreateChannelDesc<char4>(); rd.res.linear.sizeInBytes = h.size();
            cudaTextureDesc td = {}; td.readMode = cudaReadModeNormalizedFloat; cudaTextureObject_t T; CK(cudaCreateTextureObject(&T, &rd, &td, nullptr));
            kg_args a{}; a.W = dW; a.W2 = (const char *) dW; a.x = dx; a.y = dy; a.row_stride = rs; a.nrows = nrows; a.nb = nb; a.s_x_tok = K; a.s_y_tok = 8192;
            f(a, T); cudaDestroyTextureObject(T); cudaFree(dW); cudaFree(dx); cudaFree(dy); cudaFree(tab);
        };
        shape(6144, 2048, [](const kg_args & a, cudaTextureObject_t T) { cmp<4, 8, 4, 1>(a, T); cmp<4, 8, 6, 1>(a, T); cmp<4, 8, 4, 2>(a, T); cmp<4, 8, 6, 2>(a, T); cmp<4, 16, 4, 2>(a, T); });
        shape(2048, 4096, [](const kg_args & a, cudaTextureObject_t T) { cmp<8, 8, 3, 1>(a, T); cmp<8, 8, 3, 2>(a, T); });
        shape(260, 8192, [](const kg_args & a, cudaTextureObject_t T) { cmp<16, 4, 2, 2>(a, T); });
    }
}
