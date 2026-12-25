// QSA indexer scores in decode (1 to 3 tokens, many keys): score[token][key] = sum over 4 heads of w * relu(q . k) + mask.
// now = lightning_indexer_kernel_vec (one token per block, every token reads all keys again); new = keys read once for all tokens.
// usage: idxdec [device] [tokens] [keys]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_fp16.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
constexpr int D = 128, NH = 4;

template <int H> __device__ __forceinline__ void scatter(float * s, int lane) {
    if constexpr (H > 0) {
        const bool up = lane & H;
#pragma unroll
        for (int i = 0; i < H; ++i) { const float x = s[i], y = s[i + H]; s[i] = (up ? y : x) + __shfl_xor(up ? x : y, H); }
        scatter<H/2>(s, lane);
    }
}

// Decode: 1 to 3 tokens. Every warp takes its own KV keys, all tokens in registers, so each key is read once for all tokens.
template <int T, int KB, int WB, int KV, int MB>
__global__ void __launch_bounds__(32*WB, MB) idx_dec(const float * Q, const half * K, const float * W, const half * M, float * dst, int nt, int nk) {
    constexpr int NS = T*KB*NH; static_assert(NS <= 32, "one value per lane");
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float4 q[T][NH];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int h = 0; h < NH; ++h) q[t][h] = __ldg((const float4 *) (Q + (size_t) (min(t, nt - 1)*NH + h)*D) + lane);
    const int h = lane % NH, t = lane/NH % T, k = lane/(NH*T) % KB;
    const float wt = __ldg(W + min(t, nt - 1)*NH + h);
    const int k0 = (blockIdx.x*WB + w)*KV, k9 = min(k0 + KV, nk);
    for (int kk = k0; kk < k9; kk += KB) {
        float4 x[KB]; float s[NS];
#pragma unroll
        for (int j = 0; j < KB; ++j) {
            const uint2 r = __ldg((const uint2 *) (K + (size_t) min(kk + j, nk - 1)*D) + lane);
            half2 a, b; *(uint32_t *) &a = r.x; *(uint32_t *) &b = r.y;
            const float2 fa = __half22float2(a), fb = __half22float2(b); x[j] = make_float4(fa.x, fa.y, fb.x, fb.y);
        }
#pragma unroll
        for (int j = 0; j < KB; ++j)
#pragma unroll
            for (int a = 0; a < T; ++a)
#pragma unroll
                for (int b = 0; b < NH; ++b) s[(j*T + a)*NH + b] = q[a][b].x*x[j].x + q[a][b].y*x[j].y + q[a][b].z*x[j].z + q[a][b].w*x[j].w;
        scatter<NS/2>(s, lane);
#pragma unroll
        for (int o = NS; o < 32; o <<= 1) s[0] += __shfl_xor(s[0], o);
        float r = fmaxf(s[0], 0.f)*wt;
        r += __shfl_xor(r, 1); r += __shfl_xor(r, 2);
        if (lane < NS && h == 0 && kk + k < nk && t < nt) { const size_t i = (size_t) t*nk + kk + k; dst[i] = r + __half2float(__ldg(M + i)); }
    }
}

// The same with the keys loaded AH groups of KB ahead (raw half values, 2 registers per key)
template <int T, int KB, int WB, int MB, int AH>
__global__ void __launch_bounds__(32*WB, MB) idx_ah(const float * Q, const half * K, const float * W, const half * M, float * dst, int nt, int nk, int KV) {
    constexpr int NS = T*KB*NH; static_assert(NS == 32, "one value per lane");
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float4 q[T][NH];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int h = 0; h < NH; ++h) q[t][h] = __ldg((const float4 *) (Q + (size_t) (min(t, nt - 1)*NH + h)*D) + lane);
    const int h = lane % NH, t = min(lane/NH % T, nt - 1), k = lane/(NH*T);
    const bool live = h == 0 && lane/NH % T < nt;
    const float wt = __ldg(W + t*NH + h);
    const int k0 = (blockIdx.x*WB + w)*KV, k9 = min(k0 + KV, nk);
    if (k0 >= nk) return;
    const uint2 * p = (const uint2 *) (K + (size_t) k0*D) + lane;
    const half * m = M + (size_t) t*nk; float * d = dst + (size_t) t*nk;
    uint2 r[AH][KB]; half mr[AH];
#pragma unroll
    for (int a = 0; a < AH; ++a) {
#pragma unroll
        for (int j = 0; j < KB; ++j) r[a][j] = __ldg(p + (size_t) min(a*KB + j, nk - 1 - k0)*(D/4));
        mr[a] = __ldg(m + min(k0 + a*KB + k, nk - 1));
    }
    for (int kk = k0; kk < k9; kk += KB) {
        uint2 c[KB]; float s[NS];
        const half mc = mr[0];
#pragma unroll
        for (int j = 0; j < KB; ++j) c[j] = r[0][j];
#pragma unroll
        for (int a = 0; a + 1 < AH; ++a) {
#pragma unroll
            for (int j = 0; j < KB; ++j) r[a][j] = r[a + 1][j];
            mr[a] = mr[a + 1];
        }
        const int kn = kk + AH*KB;
        if (kn < k9) {
#pragma unroll
            for (int j = 0; j < KB; ++j) r[AH - 1][j] = __ldg(p + (size_t) (min(kn + j, nk - 1) - k0)*(D/4));
            mr[AH - 1] = __ldg(m + min(kn + k, nk - 1));
        }
#pragma unroll
        for (int j = 0; j < KB; ++j) {
            half2 a, b; *(uint32_t *) &a = c[j].x; *(uint32_t *) &b = c[j].y;
            const float2 fa = __half22float2(a), fb = __half22float2(b);
#pragma unroll
            for (int a = 0; a < T; ++a)
#pragma unroll
                for (int b = 0; b < NH; ++b) s[(j*T + a)*NH + b] = q[a][b].x*fa.x + q[a][b].y*fa.y + q[a][b].z*fb.x + q[a][b].w*fb.y;
        }
        scatter<16>(s, lane);
        float v = fmaxf(s[0], 0.f)*wt;
        v += __shfl_xor(v, 1); v += __shfl_xor(v, 2);
        if (live && kk + k < nk) d[kk + k] = v + __half2float(mc);
    }
}
// reads only: the floor for the loads
template <int WB, int MB>
__global__ void __launch_bounds__(32*WB, MB) idx_load(const float * Q, const half * K, const float * W, const half * M, float * dst, int nt, int nk, int KV) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int k0 = (blockIdx.x*WB + w)*KV, k9 = min(k0 + KV, nk); uint32_t s = 0;
    for (int kk = k0; kk < k9; kk += 4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { const uint2 r = __ldg((const uint2 *) (K + (size_t) min(kk + j, nk - 1)*D) + lane); s += r.x ^ r.y; }
    }
    if (s == 0x12345678) dst[0] = 1;
}

// shape of lightning_indexer_kernel_vec<8, 64, 128, 4>, the kernel used below 64 tokens: one token per block, 64 keys per block
__global__ void idx_vec(const float * Q, const half * K, const float * W, const half * M, float * dst, int nt, int nk) {
    const int w = threadIdx.y, lane = threadIdx.x, tid = w*32 + lane, t = blockIdx.y, k0 = blockIdx.x*64 + w*8;
    float4 x[8]; float sc[8] = {0};
#pragma unroll
    for (int j = 0; j < 8; ++j) { x[j] = make_float4(0, 0, 0, 0); if (k0 + j < nk) { const half * p = K + (size_t) (k0 + j)*D + 4*lane;
        x[j] = make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3])); } }
    for (int h = 0; h < NH; ++h) {
        __shared__ float ws; __shared__ float4 qs[32];
        if (tid == 0) ws = W[t*NH + h]; if (tid < 32) qs[tid] = *(const float4 *) (Q + (size_t) (t*NH + h)*D + 4*tid);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j) { const float4 q = qs[lane]; float s = q.x*x[j].x + q.y*x[j].y + q.z*x[j].z + q.w*x[j].w;
#pragma unroll
            for (int o = 16; o; o >>= 1) s += __shfl_xor(s, o); sc[j] += fmaxf(s, 0.f)*ws; }
        __syncthreads();
    }
    if (lane < 8 && k0 + lane < nk) { const size_t i = (size_t) t*nk + k0 + lane; float v = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j == lane) v = sc[j]; dst[i] = v + __half2float(M[i]); }
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0, nt = argc > 2 ? atoi(argv[2]) : 2, nk = argc > 3 ? atoi(argv[3]) : 24640;
    CK(cudaSetDevice(dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev)); printf("%s cc %d.%d\n", pr.name, pr.major, pr.minor);
    srand(1); auto rnd = [] { return rand()/(float) RAND_MAX - 0.5f; };
    std::vector<float> hq((size_t) nt*NH*D), hw((size_t) nt*NH, 1/sqrtf(D)), ho((size_t) nt*nk); std::vector<half> hk((size_t) nk*D), hm((size_t) nt*nk);
    for (auto & x : hq) x = rnd(); for (auto & x : hk) x = __float2half(rnd());
    for (size_t i = 0; i < hm.size(); ++i) hm[i] = __float2half(i % 97 == 5 ? -INFINITY : 0.f);
    float * Q, * W, * O; half * K, * M;
    CK(cudaMalloc(&Q, hq.size()*4)); CK(cudaMalloc(&W, hw.size()*4)); CK(cudaMalloc(&O, ho.size()*4)); CK(cudaMalloc(&K, hk.size()*2)); CK(cudaMalloc(&M, hm.size()*2));
    CK(cudaMemcpy(Q, hq.data(), hq.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(W, hw.data(), hw.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(K, hk.data(), hk.size()*2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(M, hm.data(), hm.size()*2, cudaMemcpyHostToDevice));
    std::vector<size_t> pos; std::vector<double> ref;
    for (int i = 0; i < 4000; ++i) { const int t = i < 40 ? nt - 1 : rand() % nt, k = i < 40 ? nk - 1 - i : rand() % nk; double s = 0;
        for (int h = 0; h < NH; ++h) { double a = 0; for (int d = 0; d < D; ++d) a += (double) hq[((size_t) t*NH + h)*D + d]*__half2float(hk[(size_t) k*D + d]); s += std::max(a, 0.0)/sqrt(D); }
        pos.push_back((size_t) t*nk + k); ref.push_back(s + __half2float(hm[pos.back()])); }
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
#define RUN(name, ...) do { CK(cudaMemset(O, 0xff, ho.size()*4)); float best = 1e9; for (int i = 0; i < 12; ++i) { CK(cudaEventRecord(e0)); __VA_ARGS__(Q, K, W, M, O, nt, nk); CK(cudaGetLastError()); \
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float t; CK(cudaEventElapsedTime(&t, e0, e1)); best = std::min(best, t); } \
    CK(cudaMemcpy(ho.data(), O, ho.size()*4, cudaMemcpyDeviceToHost)); double er = 0; \
    for (size_t i = 0; i < pos.size(); ++i) { const double x = ref[i], y = ho[pos[i]]; const double d = std::isinf(x) && x == y ? 0 : fabs(x - y); if (!(d <= er)) er = d; } \
    printf("%-44s %8.4f ms, max err %.1e\n", name, best, er); fflush(stdout); } while (0)
#define N(T, KB, WB, KV, MB) RUN("tokens " #T " keys " #KB " warps " #WB " range " #KV " blocks " #MB, idx_new<T, KB, WB, KV, MB><<<dim3((nk + KV - 1)/KV, (nt + T*WB - 1)/(T*WB)), 32*WB>>>)
#undef N
#define N(T, KB, WB, KV, MB) if (nt <= T) RUN("tokens " #T " keys " #KB " warps " #WB " range " #KV " blocks " #MB, idx_dec<T, KB, WB, KV, MB><<<(nk + WB*KV - 1)/(WB*KV), 32*WB>>>)
    RUN("vec (now)", idx_vec<<<dim3((nk + 63)/64, nt), dim3(32, 8)>>>);
    N(2, 4, 4, 32, 6); N(2, 4, 4, 16, 6);
#define A(T, KB, WB, KV, MB, AH) if (nt <= T) RUN("ahead " #AH " tokens " #T " warps " #WB " range " #KV " blocks " #MB, [&](auto... x) { idx_ah<T, KB, WB, MB, AH><<<(nk + WB*KV - 1)/(WB*KV), 32*WB>>>(x..., KV); })
#define L(WB, KV, MB) RUN("loads only warps " #WB " range " #KV " blocks " #MB, [&](auto... x) { idx_load<WB, MB><<<(nk + WB*KV - 1)/(WB*KV), 32*WB>>>(x..., KV); })
    A(2, 4, 4, 32, 6, 1); A(2, 4, 4, 16, 6, 1); A(2, 4, 4, 64, 6, 1); A(2, 4, 4, 32, 5, 1); A(2, 4, 4, 32, 4, 1); A(2, 4, 8, 32, 3, 1); A(2, 4, 8, 32, 2, 1);
    A(2, 4, 4, 32, 6, 2); A(2, 4, 4, 32, 5, 2); A(2, 4, 4, 32, 4, 2); A(2, 4, 8, 32, 2, 2);
    A(1, 8, 4, 32, 6, 1); A(1, 8, 4, 32, 4, 1);
    L(4, 32, 6); L(4, 32, 16); L(8, 32, 8);
    return 0;
}
