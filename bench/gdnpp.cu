// Gated delta net of a prompt batch (Qwen4: 16 heads of 128 x 128 per card, 8 q/k heads, 1024 tokens) with the rows spread over the
// whole warp: a lane holds 4 rows of NC columns, so k and q are read once per warp and not once per column group.
// Three launches: scales of k / q, beta, decay per token and head; the recurrence; gated norm of the output. Checked against the CPU.
// The kernel of the model (profile ab194): 5.75 ms on the K40m, 5.60 on the K40c.   usage: gdnpp [device] [tokens]
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){printf("CUDA %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
static constexpr int D = 128;
static __device__ __forceinline__ float shx(float x, int o) { return __shfl_xor(x, o); }
static __device__ __forceinline__ float wsum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += shx(x, o);
    return x;
}
template <int H> static __device__ __forceinline__ void scatter(float * s, int lane) {
    if constexpr (H > 0) {
        const bool up = lane & H;
#pragma unroll
        for (int i = 0; i < H; ++i) { const float x = s[i], y = s[i + H]; s[i] = (up ? y : x) + shx(up ? x : y, H); }
        scatter<H/2>(s, lane);
    }
}
template <int NC, int H> static __device__ __forceinline__ void gather(float * d, int lane) {
    if constexpr (H < NC) {
        const bool up = lane & H;
#pragma unroll
        for (int i = 0; i < H; ++i) { const float x = d[i], y = shx(x, H); d[i] = up ? y : x; d[i + H] = up ? x : y; }
        gather<NC, 2*H>(d, lane);
    }
}
template <int N> static __device__ __forceinline__ float reduce(float * s, int lane) {
    scatter<N/2>(s, lane); float r = s[0];
#pragma unroll
    for (int o = N; o < 32; o <<= 1) r += shx(r, o);
    return r;
}
__global__ void __launch_bounds__(256) gdn_pre(const float * q, const float * k, const float * alpha, const float * bl, const float * dt, const float * a,
        float4 * sc, int H, int Hk, int n, float eps, float qks, float scale) {
    const int lane = threadIdx.x & 31, id = blockIdx.x*8 + (threadIdx.x >> 5); if (id >= n*H) return;
    const int t = id/H, h = id - t*H, hk = h % Hk;
    const float4 x = __ldg((const float4 *) (k + (t*Hk + hk)*D) + lane), y = __ldg((const float4 *) (q + (t*Hk + hk)*D) + lane);
    const float sk = rsqrtf(wsum(x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w)/128 + eps), sq = rsqrtf(wsum(y.x*y.x + y.y*y.y + y.z*y.z + y.w*y.w)/128 + eps);
    if (lane == 0) {
        const float al = alpha[id] + dt[h], g = ((al > 20.0f) ? al : log1pf(expf(al)))*a[h];
        sc[id] = make_float4(sk*qks, sq*qks*scale, 1.0f/(1.0f + expf(-bl[id])), expf(g));
    }
}
template <int NC, int NW, int MINB, bool SMEM>
__global__ void __launch_bounds__(32*NW, MINB) gdn_main(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v, const float4 * __restrict__ sc,
        const float * s_in, float * s_out, float * dst, int H, int Hk, int n) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, h = blockIdx.y, c0 = (blockIdx.x*NW + w)*NC;
    __shared__ __align__(16) float ex[NW][NC];
    float s[NC][4];
    s_in += (h*D + c0)*D; s_out += (h*D + c0)*D; q += (h % Hk)*D; k += (h % Hk)*D; v += h*D + c0 + (lane & (NC - 1)); dst += h*D + c0 + lane; sc += h;
#pragma unroll
    for (int j = 0; j < NC; ++j) { const float4 x = ((const float4 *) (s_in + j*D))[lane]; s[j][0] = x.x; s[j][1] = x.y; s[j][2] = x.z; s[j][3] = x.w; }
    for (int t = 0; t < n; ++t) {
        const float4 c = __ldg(sc), k4 = __ldg((const float4 *) k + lane);
        const float kr[4] = { k4.x*c.x, k4.y*c.x, k4.z*c.x, k4.w*c.x };
        float d[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) d[j] = s[j][0]*kr[0] + s[j][1]*kr[1] + s[j][2]*kr[2] + s[j][3]*kr[3];
        const float4 q4 = __ldg((const float4 *) q + lane);
        d[0] = (__ldg(v) - c.w*reduce<NC>(d, lane))*c.z;
        if (SMEM) {
            if (lane < NC) ex[w][lane] = d[0];
            asm volatile("" ::: "memory");
#pragma unroll
            for (int j = 0; j < NC; j += 4) { const float4 x = *(const float4 *) &ex[w][j]; d[j] = x.x; d[j + 1] = x.y; d[j + 2] = x.z; d[j + 3] = x.w; }
        } else gather<NC, 1>(d, lane);
        float b[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) s[j][i] = c.w*s[j][i] + kr[i]*d[j];
            b[j] = s[j][0]*q4.x + s[j][1]*q4.y + s[j][2]*q4.z + s[j][3]*q4.w;
        }
        const float o = reduce<NC>(b, lane);
        if (lane < NC) *dst = o*c.y;
        q += Hk*D; k += Hk*D; v += H*D; dst += H*D; sc += H;
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) ((float4 *) (s_out + j*D))[lane] = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
}
__global__ void __launch_bounds__(256) gdn_post(const float * o, const float * w, const float * z, float * out, int H, int n, float eps) {
    const int lane = threadIdx.x & 31, id = blockIdx.x*8 + (threadIdx.x >> 5); if (id >= n*H) return;
    const float4 x = __ldg((const float4 *) (o + id*D) + lane), g = __ldg((const float4 *) (z + id*D) + lane), ww = __ldg((const float4 *) w + lane);
    const float sc = rsqrtf(wsum(x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w)/128 + eps);
    ((float4 *) (out + id*D))[lane] = make_float4((sc*x.x*ww.x)*(1.0f/(1.0f + expf(-g.x))), (sc*x.y*ww.y)*(1.0f/(1.0f + expf(-g.y))), (sc*x.z*ww.z)*(1.0f/(1.0f + expf(-g.z))), (sc*x.w*ww.w)*(1.0f/(1.0f + expf(-g.w))));
}
int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0, n = argc > 2 ? atoi(argv[2]) : 1024, H = 16, Hk = 8; CK(cudaSetDevice(dev));
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev)); printf("%s, %d tokens\n", p.name, n);
    srand(1); auto R = [](size_t m, float s) { std::vector<float> x(m); for (auto & y : x) y = s*(2.0f*rand()/RAND_MAX - 1); return x; };
    auto q = R((size_t) n*Hk*D, 1), k = R((size_t) n*Hk*D, 1), v = R((size_t) n*H*D, 1), z = R((size_t) n*H*D, 2), S = R((size_t) H*D*D, .1f), al = R(n*H, 2), bl = R(n*H, 3), dt = R(H, 1), a = R(H, .02f), w = R(D, 1); for (auto & x : a) x = -fabsf(x) - .001f;
    const float eps = 1e-6f, qks = 1/sqrtf(D), scale = 1/sqrtf(D);
    std::vector<float> Sr = S, O((size_t) n*H*D), F((size_t) n*H*D);
#pragma omp parallel for
    for (int h = 0; h < H; ++h) { std::vector<double> s(S.begin() + h*D*D, S.begin() + (h + 1)*D*D);
        for (int t = 0; t < n; ++t) { const float * K = &k[(t*Hk + h % Hk)*D], * Q = &q[(t*Hk + h % Hk)*D]; double nk = 0, nq = 0; for (int i = 0; i < D; ++i) nk += (double) K[i]*K[i], nq += (double) Q[i]*Q[i];
            const double fk = qks/sqrt(nk/D + eps), fq = qks*scale/sqrt(nq/D + eps), be = 1/(1 + exp(-(double) bl[t*H + h])), g = exp(log1p(exp((double) al[t*H + h] + dt[h]))*a[h]); double no = 0;
            for (int c = 0; c < D; ++c) { double * sc = &s[c*D], kv = 0, o = 0; for (int i = 0; i < D; ++i) kv += sc[i]*K[i]*fk; const double d = (v[(t*H + h)*D + c] - g*kv)*be;
                for (int i = 0; i < D; ++i) { sc[i] = g*sc[i] + K[i]*fk*d; o += sc[i]*Q[i]*fq; } O[(t*H + h)*D + c] = o; no += o*o; }
            const double f = 1/sqrt(no/D + eps); for (int c = 0; c < D; ++c) F[(t*H + h)*D + c] = f*O[(t*H + h)*D + c]*w[c]/(1 + exp(-(double) z[(t*H + h)*D + c])); }
        for (int i = 0; i < D*D; ++i) Sr[h*D*D + i] = s[i]; }
    auto up = [](const std::vector<float> & x) { float * d; CK(cudaMalloc(&d, x.size()*4)); CK(cudaMemcpy(d, x.data(), x.size()*4, cudaMemcpyHostToDevice)); return d; };
    float * dq = up(q), * dk = up(k), * dv = up(v), * dz = up(z), * dS = up(S), * da = up(al), * db = up(bl), * dd = up(dt), * dA = up(a), * dw = up(w), * dSo = up(S), * dO = up(O), * dF = up(F); float4 * sc; CK(cudaMalloc(&sc, n*H*16));
    cudaEvent_t ev[4]; for (auto & x : ev) CK(cudaEventCreate(&x));
    auto err = [&](float * d, const std::vector<float> & r) { std::vector<float> x(r.size()); CK(cudaMemcpy(x.data(), d, x.size()*4, cudaMemcpyDeviceToHost)); double a = 0, b = 0; for (size_t i = 0; i < x.size(); ++i) a += pow((double) x[i] - r[i], 2), b += pow((double) r[i], 2); return sqrt(a/b); };
    auto go = [&](const char * nm, auto kern, int NC, int NW) { std::vector<float> T[3]; const int nb = (n*H + 7)/8; CK(cudaMemset(dO, 0, O.size()*4)); CK(cudaMemset(dF, 0, F.size()*4));
        for (int r = 0; r < 9; ++r) { CK(cudaEventRecord(ev[0])); gdn_pre<<<nb, 256>>>(dq, dk, da, db, dd, dA, sc, H, Hk, n, eps, qks, scale); CK(cudaEventRecord(ev[1]));
            kern(dim3(D/(NC*NW), H), dim3(32*NW)); CK(cudaEventRecord(ev[2])); gdn_post<<<nb, 256>>>(dO, dw, dz, dF, H, n, eps); CK(cudaEventRecord(ev[3])); CK(cudaEventSynchronize(ev[3])); CK(cudaGetLastError());
            for (int i = 0; i < 3; ++i) { float ms; CK(cudaEventElapsedTime(&ms, ev[i], ev[i + 1])); T[i].push_back(ms); } }
        for (auto & x : T) std::sort(x.begin(), x.end());
        printf("%-34s pre %.3f  main %.3f  post %.3f  = %.3f ms   error: out %.1e state %.1e final %.1e\n", nm, T[0][4], T[1][4], T[2][4], T[0][4] + T[1][4] + T[2][4], err(dO, O), err(dSo, Sr), err(dF, F)); };
#define GO(NC, NW, MB, SM) go("cols " #NC " warps " #NW " minb " #MB " smem " #SM, [&](dim3 g, dim3 b) { gdn_main<NC, NW, MB, SM><<<g, b>>>(dq, dk, dv, sc, dS, dSo, dO, H, Hk, n); }, NC, NW)
    GO(4, 4, 8, false); GO(8, 1, 16, false); GO(8, 2, 8, false); GO(8, 2, 9, false); GO(8, 2, 8, true); GO(8, 4, 4, false); GO(8, 4, 5, true); GO(16, 1, 9, false); GO(16, 1, 8, true); GO(16, 2, 4, false); GO(16, 2, 5, true);
}
