// QSA indexer scores for a prompt batch: score[token][key] = sum over 4 heads of w * relu(q . k) + mask, 128 dims, keys F16.
// old = shape of lightning_indexer_kernel_tile (keys and queries staged in shared memory, 33 KB per block = 1 block per SMX on cc 3.5).
// new: a warp keeps T tokens x 4 heads in registers, 4 dims per lane, KB keys at once, reduce-scatter over the lanes.
// usage: idxpp [device] [tokens] [keys]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_fp16.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
constexpr int D = 128, NH = 4;

__global__ void idx_old(const float * Q, const half * K, const float * W, const half * M, float * dst, int nt, int nk) {
    constexpr int TB = 8, KV = 64, KL = 32, KPT = 2;
    const int tid = threadIdx.x, k0 = blockIdx.x*KV, t0 = blockIdx.y*TB;
    __shared__ half2 ks[KV][D/2 + 1]; __shared__ float2 qs[NH][TB][D/2]; __shared__ float ws[NH][TB];
#pragma unroll
    for (int i = tid; i < KV*(D/4); i += 256) { const int r = i/(D/4), c = i % (D/4); half2 lo = make_half2(0.f, 0.f), hi = lo;
        if (k0 + r < nk) { const half2 * p = (const half2 *) (K + (size_t) (k0 + r)*D); lo = p[2*c]; hi = p[2*c + 1]; } ks[r][2*c] = lo; ks[r][2*c + 1] = hi; }
    if (tid < NH*TB) ws[tid/TB][tid % TB] = W[(t0 + tid % TB)*NH + tid/TB];
#pragma unroll
    for (int i = tid; i < NH*TB*(D/4); i += 256) { const int h = i/(TB*(D/4)), r = i/(D/4) % TB, c = i % (D/4);
        const float4 v = *(const float4 *) (Q + (size_t) ((t0 + r)*NH + h)*D + 4*c); qs[h][r][2*c] = make_float2(v.x, v.y); qs[h][r][2*c + 1] = make_float2(v.z, v.w); }
    __syncthreads();
    const int kl = tid % KL, tl = tid/KL; float qk[NH][KPT] = {{0}};
#pragma unroll 8
    for (int c = 0; c < D/2; ++c) { float2 kv[KPT];
#pragma unroll
        for (int j = 0; j < KPT; ++j) kv[j] = __half22float2(ks[kl + j*KL][c]);
#pragma unroll
        for (int h = 0; h < NH; ++h) { const float2 q = qs[h][tl][c];
#pragma unroll
            for (int j = 0; j < KPT; ++j) { qk[h][j] = fmaf(kv[j].x, q.x, qk[h][j]); qk[h][j] = fmaf(kv[j].y, q.y, qk[h][j]); } } }
#pragma unroll
    for (int j = 0; j < KPT; ++j) { float s = 0;
#pragma unroll
        for (int h = 0; h < NH; ++h) s += fmaxf(qk[h][j], 0.f)*ws[h][tl];
        const int k = k0 + kl + j*KL; if (k < nk) dst[(size_t) (t0 + tl)*nk + k] = s + __half2float(M[(size_t) (t0 + tl)*nk + k]); }
}

template <int H> __device__ __forceinline__ void scatter(float * s, int lane) {
    if constexpr (H > 0) {
        const bool up = lane & H;
#pragma unroll
        for (int i = 0; i < H; ++i) { const float x = s[i], y = s[i + H]; s[i] = (up ? y : x) + __shfl_xor(up ? x : y, H); }
        scatter<H/2>(s, lane);
    }
}

// WB warps per block share KV keys (the texture cache serves the repeated reads), T*KB*NH <= 32 values per reduction
template <int T, int KB, int WB, int KV, int MB>
__global__ void __launch_bounds__(32*WB, MB) idx_new(const float * Q, const half * K, const float * W, const half * M, float * dst, int nt, int nk) {
    constexpr int NS = T*KB*NH;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, t0 = (blockIdx.y*WB + w)*T;
    if (t0 >= nt) return;
    float4 q[T][NH];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int h = 0; h < NH; ++h) q[t][h] = __ldg((const float4 *) (Q + (size_t) ((t0 + t)*NH + h)*D) + lane);
    const int h = lane % NH, t = lane/NH % T, k = lane/(NH*T) % KB;
    const float wt = __ldg(W + (t0 + t)*NH + h);
    const int k0 = blockIdx.x*KV, k9 = min(k0 + KV, nk);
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
        if (lane < NS && h == 0 && kk + k < nk && t0 + t < nt) { const size_t i = (size_t) (t0 + t)*nk + kk + k; dst[i] = r + __half2float(__ldg(M + i)); }
    }
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0, nt = argc > 2 ? atoi(argv[2]) : 1024, nk = argc > 3 ? atoi(argv[3]) : 10752;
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
#define RUN(name, ...) do { CK(cudaMemset(O, 0xff, ho.size()*4)); float best = 1e9; for (int i = 0; i < 4; ++i) { CK(cudaEventRecord(e0)); __VA_ARGS__(Q, K, W, M, O, nt, nk); CK(cudaGetLastError()); \
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float t; CK(cudaEventElapsedTime(&t, e0, e1)); best = std::min(best, t); } \
    CK(cudaMemcpy(ho.data(), O, ho.size()*4, cudaMemcpyDeviceToHost)); double er = 0; \
    for (size_t i = 0; i < pos.size(); ++i) { const double x = ref[i], y = ho[pos[i]]; const double d = std::isinf(x) && x == y ? 0 : fabs(x - y); if (!(d <= er)) er = d; } \
    printf("%-44s %7.2f ms, max err %.1e\n", name, best, er); fflush(stdout); } while (0)
#define N(T, KB, WB, KV, MB) RUN("tokens " #T " keys " #KB " warps " #WB " range " #KV " blocks " #MB, idx_new<T, KB, WB, KV, MB><<<dim3((nk + KV - 1)/KV, (nt + T*WB - 1)/(T*WB)), 32*WB>>>)
    RUN("old", idx_old<<<dim3((nk + 63)/64, (nt + 7)/8), 256>>>);
    N(2, 4, 8, 64, 2); N(2, 4, 8, 128, 2); N(2, 4, 8, 256, 2); N(2, 4, 8, 128, 3); N(2, 4, 4, 128, 4); N(2, 4, 4, 128, 6); N(2, 4, 4, 512, 6);
    N(2, 2, 8, 128, 3); N(2, 2, 4, 256, 6); N(4, 2, 8, 128, 2); N(4, 2, 4, 256, 4); N(4, 1, 4, 256, 4); N(1, 8, 8, 128, 3); N(1, 4, 8, 128, 4);
    return 0;
}
