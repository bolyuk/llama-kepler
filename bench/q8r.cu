// q8_0 GEMV with a row-repacked layout: per row [d_0..d_{nb-1} (fp16)] [qs_0 .. qs_{nb-1} (32 B each)], same size as q8_0.
// Compared with a pure read of the same bytes. Timed as a CUDA graph of 200 launches (us per launch, incl. node gap).
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

__device__ __forceinline__ float wsum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o); return v; }

__global__ void k_read(const uint4 * p, size_t n, float * out) {
    uint32_t s = 0;
    for (size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x*blockDim.x) { uint4 v = __ldg(p + i); s ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (s == 0x12345) out[0] = s;
}

__device__ __forceinline__ float dot32(const uint4 q0, const uint4 q1, const float4 * xp) {
    const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 xv = __ldg(xp + i);
        s = fmaf((float)(int8_t)(w[i]      ), xv.x, s);
        s = fmaf((float)(int8_t)(w[i] >>  8), xv.y, s);
        s = fmaf((float)(int8_t)(w[i] >> 16), xv.z, s);
        s = fmaf((float)(int8_t)(w[i] >> 24), xv.w, s);
    }
    return s;
}
// wide rows: block = NW warps x RB rows; warps split the row's blocks (b = warp*32 + lane + 32*NW*j)
template <int NW, int RB, int MINB>
__global__ void __launch_bounds__(NW*32, MINB) k_wide(const uint8_t * W, const float * x, float * y, int nrows, int nb) {
    __shared__ float red[NW][RB];
    const int warp = threadIdx.x/32, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x*RB;
    const size_t rs = 34*(size_t)nb;
    float acc[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) acc[r] = 0.f;
    for (int b = warp*32 + lane; b < nb; b += 32*NW) {
        uint4 q[RB][2]; float d[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const uint8_t * row = W + (size_t) min(row0 + r, nrows - 1)*rs;
            d[r] = __half2float(__ldg((const __half *) row + b));
            const uint4 * qp = (const uint4 *) (row + 2*nb + 32*b);
            q[r][0] = __ldg(qp); q[r][1] = __ldg(qp + 1);
        }
        const float4 * xp = (const float4 *) (x + 32*b);
#pragma unroll
        for (int r = 0; r < RB; ++r) acc[r] = fmaf(d[r], dot32(q[r][0], q[r][1], xp), acc[r]);
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) { const float v = wsum(acc[r]); if (lane == 0) red[warp][r] = v; }
    __syncthreads();
    if (threadIdx.x < RB && row0 + threadIdx.x < nrows) { float s = 0; for (int w = 0; w < NW; ++w) s += red[w][threadIdx.x]; y[row0 + threadIdx.x] = s; }
}
// narrow rows (nb = 8): 8 lanes per row, 4 rows per warp step; x of the lane's block stays in registers
template <int NW, int RPW, int MINB>
__global__ void __launch_bounds__(NW*32, MINB) k_narrow8(const uint8_t * W, const float * x, float * y, int nrows) {
    const int warp = threadIdx.x/32, lane = threadIdx.x & 31, b = lane & 7, sub = lane >> 3;
    float4 xv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = __ldg((const float4 *) (x + 32*b) + i);
    const int rbase = (blockIdx.x*NW + warp)*RPW*4;
#pragma unroll
    for (int it = 0; it < RPW; ++it) {
        const int row = rbase + it*4 + sub;
        if (row >= nrows) break;
        const uint8_t * rp = W + (size_t) row*272;
        const float d = __half2float(__ldg((const __half *) rp + b));
        const uint4 * qp = (const uint4 *) (rp + 16 + 32*b);
        const uint4 q0 = __ldg(qp), q1 = __ldg(qp + 1);
        const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s = fmaf((float)(int8_t)(w[i]      ), xv[i].x, s);
            s = fmaf((float)(int8_t)(w[i] >>  8), xv[i].y, s);
            s = fmaf((float)(int8_t)(w[i] >> 16), xv[i].z, s);
            s = fmaf((float)(int8_t)(w[i] >> 24), xv[i].w, s);
        }
        s *= d;
        s += __shfl_xor_sync(0xffffffff, s, 1); s += __shfl_xor_sync(0xffffffff, s, 2); s += __shfl_xor_sync(0xffffffff, s, 4);
        if (b == 0) y[row] = s;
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
    struct shp { int K, N; const char * name; } shapes[] = {{8192, 260, "hc_down_inject"}, {256, 8192, "hc_up"}, {2048, 512, "shexp gate"},
        {512, 2048, "shexp down"}, {4096, 2048, "ssm_out"}, {2048, 8192, "attn_q"}, {2048, 12288, "attn_qkv_gate"}};
    for (auto sh : shapes) {
        const int nb = sh.K/32; const size_t rs = 34*(size_t)nb, bytes = rs*sh.N;
        std::vector<uint8_t> hw(bytes); std::vector<float> hx(sh.K);
        srand(1);
        for (int r = 0; r < sh.N; ++r) { uint8_t * row = &hw[r*rs]; for (int b = 0; b < nb; ++b) { __half h = __float2half(0.001f*(1 + rand()%100)); memcpy(row + 2*b, &h, 2); for (int i = 0; i < 32; ++i) row[2*nb + 32*b + i] = (uint8_t)(rand()%255 - 127); } }
        for (int i = 0; i < sh.K; ++i) hx[i] = (rand()%2000 - 1000)/1000.f;
        std::vector<double> ref(sh.N);
        for (int r = 0; r < sh.N; ++r) { double t = 0; const uint8_t * row = &hw[r*rs]; for (int b = 0; b < nb; ++b) { __half h; memcpy(&h, row + 2*b, 2); double d = __half2float(h); double u = 0; for (int i = 0; i < 32; ++i) u += (int8_t)row[2*nb+32*b+i]*(double)hx[32*b+i]; t += d*u; } ref[r] = t; }
        uint8_t * dw; float * dx, * dy; CK(cudaMalloc(&dw, bytes)); CK(cudaMalloc(&dx, 4*sh.K)); CK(cudaMalloc(&dy, 4*sh.N));
        CK(cudaMemcpy(dw, hw.data(), bytes, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, hx.data(), 4*sh.K, cudaMemcpyHostToDevice));
        auto check = [&]() { std::vector<float> hy(sh.N); cudaMemcpy(hy.data(), dy, 4*sh.N, cudaMemcpyDeviceToHost); double e = 0; for (int r = 0; r < sh.N; ++r) e = fmax(e, fabs(hy[r]-ref[r])/(1e-3+fabs(ref[r]))); return e; };
        float t_read = 1e9; int best_g = 0;
        for (int g : {60, 120, 240, 480, 960}) { float t = tgraph(s, [&]{ k_read<<<g, 256, 0, s>>>((const uint4 *) dw, bytes/16, dy); }); if (t < t_read) { t_read = t; best_g = g; } }
        printf("dev %d %-14s [%5d x %5d] %6.2f MB  read %6.1f us (%3.0f GB/s, grid %d)\n", dev, sh.name, sh.K, sh.N, bytes/1e6, t_read, bytes/t_read/1e3, best_g);
        if (nb == 8) {
#define N8(NW, RPW, MB) { float t = tgraph(s, [&]{ k_narrow8<NW, RPW, MB><<<(sh.N/4/RPW + NW - 1)/NW, NW*32, 0, s>>>(dw, dx, dy, sh.N); }); printf("    narrow8 NW%d RPW%d     %6.1f us (%3.0f GB/s) err %.1e\n", NW, RPW, t, bytes/t/1e3, check()); }
            N8(4, 1, 8) N8(4, 2, 8) N8(4, 4, 8) N8(8, 2, 4) N8(8, 4, 4) N8(2, 4, 16)
        } else {
#define WD(NW, RB, MB) { float t = tgraph(s, [&]{ k_wide<NW, RB, MB><<<(sh.N + RB - 1)/RB, NW*32, 0, s>>>(dw, dx, dy, sh.N, nb); }); printf("    wide NW%d RB%d        %6.1f us (%3.0f GB/s) err %.1e\n", NW, RB, t, bytes/t/1e3, check()); }
            WD(1, 1, 16) WD(1, 2, 16) WD(1, 4, 8) WD(2, 1, 8) WD(2, 2, 8) WD(2, 4, 8) WD(4, 1, 4) WD(4, 2, 4) WD(8, 1, 2) WD(8, 2, 2)
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dy);
    }
    return 0;
}
