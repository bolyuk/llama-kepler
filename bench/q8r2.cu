// q8r (row-repacked q8_0) GEMV for NC = 1..2 columns: current wide kernel (x re-read per RB rows) vs "xr": each lane owns
// one 32-weight block of K, keeps x of that block in registers and walks RB rows. Timed as a CUDA graph of 200 launches.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

__device__ __forceinline__ float wsum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o); return v; }

__device__ __forceinline__ void dotreg(const uint4 q0, const uint4 q1, const float4 (&xv)[8], float & s) {
    const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s = fmaf((float)(int8_t)(w[i]      ), xv[i].x, s);
        s = fmaf((float)(int8_t)(w[i] >>  8), xv[i].y, s);
        s = fmaf((float)(int8_t)(w[i] >> 16), xv[i].z, s);
        s = fmaf((float)(int8_t)(w[i] >> 24), xv[i].w, s);
    }
}
__device__ __forceinline__ void dotreg2(const uint4 q0, const uint4 q1, const float4 (&x0)[8], const float4 (&x1)[8], float & s0, float & s1) {
    const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float f0 = (float)(int8_t)(w[i]), f1 = (float)(int8_t)(w[i] >> 8), f2 = (float)(int8_t)(w[i] >> 16), f3 = (float)(int8_t)(w[i] >> 24);
        s0 = fmaf(f0, x0[i].x, s0); s0 = fmaf(f1, x0[i].y, s0); s0 = fmaf(f2, x0[i].z, s0); s0 = fmaf(f3, x0[i].w, s0);
        s1 = fmaf(f0, x1[i].x, s1); s1 = fmaf(f1, x1[i].y, s1); s1 = fmaf(f2, x1[i].z, s1); s1 = fmaf(f3, x1[i].w, s1);
    }
}

// the current llama.cpp kernel for NC columns (NC == 2 path: both x in registers per block, weights converted once)
template <int NW, int RB, int MINB, int NC>
__global__ void __launch_bounds__(NW*32, MINB) k_wide(const uint8_t * W, const float * x, int sx, float * y, int sy, int nrows, int nb) {
    __shared__ float red[NW][RB][NC];
    const int warp = threadIdx.x/32, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x*RB;
    const size_t rs = 34*(size_t)nb;
    float acc[RB][NC];
#pragma unroll
    for (int r = 0; r < RB; ++r) for (int c = 0; c < NC; ++c) acc[r][c] = 0.f;
    for (int b = warp*32 + lane; b < nb; b += 32*NW) {
        uint4 q[RB][2]; float d[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const uint8_t * row = W + (size_t) min(row0 + r, nrows - 1)*rs;
            d[r] = __half2float(__ldg((const __half *) row + b));
            const uint4 * qp = (const uint4 *) (row + 2*nb + 32*b);
            q[r][0] = __ldg(qp); q[r][1] = __ldg(qp + 1);
        }
        float4 xv[NC][8];
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) xv[c][i] = __ldg((const float4 *) (x + c*sx + 32*b) + i);
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            if constexpr (NC == 2) { float s0 = 0, s1 = 0; dotreg2(q[r][0], q[r][1], xv[0], xv[1], s0, s1); acc[r][0] = fmaf(d[r], s0, acc[r][0]); acc[r][1] = fmaf(d[r], s1, acc[r][1]); }
            else { float s = 0; dotreg(q[r][0], q[r][1], xv[0], s); acc[r][0] = fmaf(d[r], s, acc[r][0]); }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) for (int c = 0; c < NC; ++c) { const float v = wsum(acc[r][c]); if (lane == 0) red[warp][r][c] = v; }
    __syncthreads();
    if (threadIdx.x < RB*NC) { const int r = threadIdx.x % RB, c = threadIdx.x / RB; if (row0 + r < nrows) { float s = 0; for (int w = 0; w < NW; ++w) s += red[w][r][c]; y[c*sy + row0 + r] = s; } }
}

// reduce V values per lane over the warp with a halving butterfly: V + V/2 + ... shuffles instead of 5*V.
// on return lane l holds the full sum of value (l >> (5 - log2 V)) ... see below: value index v ends in lanes with (lane & (V-1)) == bitrev? -> use simple layout:
// step k (o = 16, 8, ...): lanes with (lane & o) keep the upper half of their values. after log2(V) steps lane keeps 1 value whose index is
// built from the lane bits 16, 8, ... (msb first); the remaining shuffles (o < 32/V) sum the partials.
template <int V>
__device__ __forceinline__ float bfly(float (&v)[V], const int lane) {
    int n = V;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        if (n > 1) {
            const bool up = lane & o;
#pragma unroll
            for (int i = 0; i < V/2; ++i) {
                if (i < n/2) {
                    const float send = up ? v[i] : v[i + n/2];
                    const float keep = up ? v[i + n/2] : v[i];
                    v[i] = keep + __shfl_xor_sync(0xffffffff, send, o);
                }
            }
            n /= 2;
        } else {
            v[0] += __shfl_xor_sync(0xffffffff, v[0], o);
        }
    }
    return v[0];
}
// value index held by a lane after bfly<V>: bits of lane at 16, 8, ... (log2 V of them), msb first
template <int V>
__device__ __forceinline__ int bfly_idx(const int lane) {
    int idx = 0, n = V;
    for (int o = 16; n > 1; o >>= 1, n >>= 1) idx = 2*idx + ((lane & o) ? 1 : 0);
    // the halves: v[i] for up keeps old v[i + n/2] -> index offset n/2 per step: idx bits are msb-first offsets
    return idx;
}

// xr: NW = nb/32 warps, lane owns block b = 32*warp + lane, x of all NC columns in registers; a CTA walks RB rows, U at a time
template <int NW, int RB, int U, int MINB, int NC, bool BF>
__global__ void __launch_bounds__(NW*32, MINB) k_xr(const uint8_t * W, const float * x, int sx, float * y, int sy, int nrows, int nb) {
    __shared__ float red[NW][RB*NC];
    const int warp = threadIdx.x/32, lane = threadIdx.x & 31;
    const int b = warp*32 + lane;
    const int row0 = blockIdx.x*RB;
    const size_t rs = 34*(size_t)nb;
    float4 xv[NC][8];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[c][i] = __ldg((const float4 *) (x + c*sx + 32*b) + i);
    float acc[RB*NC];
#pragma unroll
    for (int r0 = 0; r0 < RB; r0 += U) {
        uint4 q[U][2]; float d[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint8_t * row = W + (size_t) min(row0 + r0 + u, nrows - 1)*rs;
            d[u] = __half2float(__ldg((const __half *) row + b));
            const uint4 * qp = (const uint4 *) (row + 2*nb + 32*b);
            q[u][0] = __ldg(qp); q[u][1] = __ldg(qp + 1);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if constexpr (NC == 2) { float s0 = 0, s1 = 0; dotreg2(q[u][0], q[u][1], xv[0], xv[1], s0, s1); acc[(r0+u)*2] = d[u]*s0; acc[(r0+u)*2 + 1] = d[u]*s1; }
            else { float s = 0; dotreg(q[u][0], q[u][1], xv[0], s); acc[r0+u] = d[u]*s; }
        }
    }
    if constexpr (BF && (RB*NC & (RB*NC - 1)) == 0 && RB*NC <= 32) {
        const float v = bfly<RB*NC>(acc, lane);
        if ((lane & (32/(RB*NC) - 1)) == 0) red[warp][bfly_idx<RB*NC>(lane)] = v;
    } else {
#pragma unroll
        for (int i = 0; i < RB*NC; ++i) { const float v = wsum(acc[i]); if (lane == 0) red[warp][i] = v; }
    }
    __syncthreads();
    if (threadIdx.x < RB*NC) {
        const int i = threadIdx.x, r = NC == 2 ? i/2 : i, c = NC == 2 ? i%2 : 0;
        if (row0 + r < nrows) { float s = 0; for (int w = 0; w < NW; ++w) s += red[w][i]; y[c*sy + row0 + r] = s; }
    }
}

template <typename F> float tgraph(cudaStream_t s, F launch) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 200; ++i) launch();
    CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
    float best = 1e9;
    for (int r = 0; r < 5; ++r) { cudaEventRecord(a, s); cudaGraphLaunch(ge, s); cudaEventRecord(b, s); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); best = fminf(best, ms); }
    CK(cudaGetLastError());
    return 1000*best/200;
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0; CK(cudaSetDevice(dev));
    cudaStream_t s; cudaStreamCreate(&s);
    struct shp { int K, N; const char * name; } shapes[] = {{2048, 512, "shexp gate"}, {4096, 2048, "ssm_out"}, {2048, 8192, "attn_q"},
        {2048, 12288, "attn_qkv_gate"}, {8192, 260, "hc_down_inject"}};
    for (auto sh : shapes) {
        const int nb = sh.K/32; const size_t rs = 34*(size_t)nb, bytes = rs*sh.N;
        std::vector<uint8_t> hw(bytes); std::vector<float> hx(2*sh.K);
        srand(1);
        for (int r = 0; r < sh.N; ++r) { uint8_t * row = &hw[r*rs]; for (int b = 0; b < nb; ++b) { __half h = __float2half(0.001f*(1 + rand()%100)); memcpy(row + 2*b, &h, 2); for (int i = 0; i < 32; ++i) row[2*nb + 32*b + i] = (uint8_t)(rand()%255 - 127); } }
        for (int i = 0; i < 2*sh.K; ++i) hx[i] = (rand()%2000 - 1000)/1000.f;
        std::vector<double> ref(2*sh.N);
        for (int c = 0; c < 2; ++c) for (int r = 0; r < sh.N; ++r) { double t = 0; const uint8_t * row = &hw[r*rs]; for (int b = 0; b < nb; ++b) { __half h; memcpy(&h, row + 2*b, 2); double d = __half2float(h); double u = 0; for (int i = 0; i < 32; ++i) u += (int8_t)row[2*nb+32*b+i]*(double)hx[c*sh.K + 32*b+i]; t += d*u; } ref[c*sh.N + r] = t; }
        uint8_t * dw; float * dx, * dy; CK(cudaMalloc(&dw, bytes)); CK(cudaMalloc(&dx, 8*sh.K)); CK(cudaMalloc(&dy, 8*sh.N));
        CK(cudaMemcpy(dw, hw.data(), bytes, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, hx.data(), 8*sh.K, cudaMemcpyHostToDevice));
        auto check = [&](int nc) { std::vector<float> hy(2*sh.N); CK(cudaMemset(dy, 0, 0)); cudaMemcpy(hy.data(), dy, 8*sh.N, cudaMemcpyDeviceToHost); double e = 0; for (int i = 0; i < nc*sh.N; ++i) e = fmax(e, fabs(hy[i]-ref[i])/(1e-3+fabs(ref[i]))); return e; };
        printf("dev %d %-14s [%5d x %5d] %6.2f MB\n", dev, sh.name, sh.K, sh.N, bytes/1e6);
#define WD(NW, RB, MB, NC) { CK(cudaMemset(dy, 0, 8*sh.N)); float t = tgraph(s, [&]{ k_wide<NW, RB, MB, NC><<<(sh.N + RB - 1)/RB, NW*32, 0, s>>>(dw, dx, sh.K, dy, sh.N, sh.N, nb); }); printf("    wide NW%d RB%d NC%d          %6.1f us (%3.0f GB/s) err %.1e\n", NW, RB, NC, t, bytes/t/1e3, check(NC)); }
#define XR(NW, RB, U, MB, NC, BF) { CK(cudaMemset(dy, 0, 8*sh.N)); float t = tgraph(s, [&]{ k_xr<NW, RB, U, MB, NC, BF><<<(sh.N + RB - 1)/RB, NW*32, 0, s>>>(dw, dx, sh.K, dy, sh.N, sh.N, nb); }); printf("    xr NW%d RB%2d U%d MB%d NC%d BF%d %6.1f us (%3.0f GB/s) err %.1e\n", NW, RB, U, MB, NC, (int) BF, t, bytes/t/1e3, check(NC)); }
        WD(2, 2, 8, 1) WD(2, 4, 8, 1) WD(2, 2, 8, 2)
        if (nb == 64) {
            XR(2, 4, 2, 8, 1, false) XR(2, 8, 2, 8, 1, false) XR(2, 8, 4, 8, 1, false) XR(2, 8, 2, 8, 1, true) XR(2, 16, 4, 4, 1, true)
            XR(2, 4, 2, 8, 2, false) XR(2, 4, 2, 8, 2, true) XR(2, 8, 2, 6, 2, true) XR(2, 8, 4, 6, 2, true) XR(2, 16, 2, 4, 2, true) XR(2, 16, 4, 4, 2, true)
        } else if (nb == 128) {
            XR(4, 4, 2, 4, 1, true) XR(4, 8, 2, 4, 1, true) XR(4, 4, 2, 4, 2, true) XR(4, 8, 2, 3, 2, true) XR(4, 8, 4, 3, 2, true) XR(4, 16, 2, 2, 2, true)
        } else if (nb == 256) {
            XR(8, 2, 2, 2, 1, true) XR(8, 4, 2, 2, 1, true) XR(8, 2, 2, 2, 2, true) XR(8, 4, 2, 1, 2, true) XR(8, 4, 4, 1, 2, true)
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dy);
    }
    return 0;
}
