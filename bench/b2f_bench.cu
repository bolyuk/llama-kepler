// Microbench: exact I2F vs bit-exact 0x4B000000 PRMT+FADD for int8 -> float in q8r GEMV on Kepler (sm_35/sm_37)
// build: /opt/llm/cuda-11.8/bin/nvcc -O3 -std=c++17 -arch=sm_35 -o b2f_bench b2f_bench.cu
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

static __device__ __forceinline__ float b2f_magic(uint32_t u_xor80, uint32_t sel) {
    // u_xor80 = 4 bytes where each byte is (uint8_t)(int8_t(q) ^ 0x80) = q + 128 in [0..255]
    // PRMT puts byte b into byte 0 of 0x4B000000 -> exact float (2^23 + q + 128); subtracting 8388736.0f gives exact float(q)
    return __uint_as_float(__byte_perm(u_xor80, 0x4B000000u, sel)) - 8388736.0f;
}

template <int NW, int RPW, int MINB, int NC, bool MAGIC>
__global__ void __launch_bounds__(NW * 32, MINB) q8r_t2_cmp(
        const char * __restrict__ W, const int64_t rs, const int nrows, const int nb,
        const float * __restrict__ x, const int64_t sx, float * __restrict__ y, const int64_t sy) {
    __shared__ float red[2][NW][RPW * NC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int b  = warp * 16 + (lane >> 1);
    const int hb = lane & 1;
    float4 xv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 * xp = (const float4 *) (x + c * sx + b * 32 + hb * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) xv[c][i] = __ldg(xp + i);
    }
    const int64_t qoff = 2 * nb + (int64_t) b * 32 + hb * 16;
    const int ng = (nrows + RPW - 1) / RPW;
    int buf = 0;
    for (int g = blockIdx.x; g < ng; g += gridDim.x) {
        const int row0 = g * RPW;
        float acc[RPW * NC];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const char * rp = W + (int64_t) min(row0 + r, nrows - 1) * rs;
            const float d = __half2float(__ldg((const half *) rp + b));
            const uint4 q = __ldg((const uint4 *) (rp + qoff));
            const uint32_t ws[4] = {q.x, q.y, q.z, q.w};
            float s[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float f0, f1, f2, f3;
                if constexpr (MAGIC) {
                    const uint32_t u = ws[i] ^ 0x80808080u;
                    f0 = b2f_magic(u, 0x7650u);
                    f1 = b2f_magic(u, 0x7651u);
                    f2 = b2f_magic(u, 0x7652u);
                    f3 = b2f_magic(u, 0x7653u);
                } else {
                    f0 = (float) (int8_t) (ws[i]      );
                    f1 = (float) (int8_t) (ws[i] >>  8);
                    f2 = (float) (int8_t) (ws[i] >> 16);
                    f3 = (float) (int8_t) (ws[i] >> 24);
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s[c] = fmaf(f0, xv[c][i].x, s[c]);
                    s[c] = fmaf(f1, xv[c][i].y, s[c]);
                    s[c] = fmaf(f2, xv[c][i].z, s[c]);
                    s[c] = fmaf(f3, xv[c][i].w, s[c]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[r * NC + c] = d * s[c];
        }
        constexpr int VP = RPW * NC;
        int len = VP;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            if (len > 1) {
                const bool up = lane & o; const int h = len >> 1;
#pragma unroll
                for (int i = 0; i < 16; ++i) if (i < h) {
                    const float send = up ? acc[i] : acc[i + h];
                    const float keep = up ? acc[i + h] : acc[i];
                    acc[i] = keep + __shfl_xor_sync(0xffffffff, send, o, 32);
                }
                len = h;
            } else {
                acc[0] += __shfl_xor_sync(0xffffffff, acc[0], o, 32);
            }
        }
        constexpr int SP = 32 / VP;
        if (lane % SP == 0) red[buf][warp][lane / SP] = acc[0];
        __syncthreads();
        if (tid < VP) {
            const int rr = tid / NC, cc = tid % NC;
            if (row0 + rr < nrows) {
                float u = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) u += red[buf][w][tid];
                y[cc * sy + row0 + rr] = u;
            }
        }
        buf ^= 1;
    }
}

template <typename F> float tgraph(cudaStream_t s, F launch) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 100; ++i) launch();
    CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
    float best = 1e9f;
    for (int r = 0; r < 5; ++r) {
        cudaEventRecord(a, s); cudaGraphLaunch(ge, s); cudaEventRecord(b, s); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); best = fminf(best, ms);
    }
    CK(cudaGetLastError());
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaEventDestroy(a); cudaEventDestroy(b);
    return 1000.0f * best / 100.0f;
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    const int nrows = 6144, K = 2048, nb = K / 32;
    const int64_t rs = nb * 34;
    printf("dev %d (%s, cc %d.%d) q8r I2F vs 0x4B000000 [%d x %d]\n", dev, prop.name, prop.major, prop.minor, nrows, K);
    std::vector<uint8_t> hW((size_t)nrows * rs);
    std::vector<float> hX(4 * K);
    srand(1);
    for (auto & b : hW) b = rand() & 0xFF;
    for (int r = 0; r < nrows; ++r) for (int b = 0; b < nb; ++b) ((uint16_t *)(hW.data() + (size_t)r*rs))[b] = 0x3C00; // 1.0f
    for (auto & v : hX) v = (rand()%2001 - 1000) / 1000.f;
    char * dW; float * dX, * dY0, * dY1;
    CK(cudaMalloc(&dW, hW.size())); CK(cudaMalloc(&dX, 4*K*4)); CK(cudaMalloc(&dY0, 4*nrows*4)); CK(cudaMalloc(&dY1, 4*nrows*4));
    CK(cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dX, hX.data(), 4*K*4, cudaMemcpyHostToDevice));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    const int nsm = prop.multiProcessorCount;

    auto run = [&](auto nc_t, auto rpw_t, auto mb_t) {
        constexpr int NC = decltype(nc_t)::value, RPW = decltype(rpw_t)::value, MB = decltype(mb_t)::value;
        const int grid = std::min((nrows + RPW - 1) / RPW, nsm * MB);
        float u0 = tgraph(st, [&]{ q8r_t2_cmp<4, RPW, MB, NC, false><<<grid, 128, 0, st>>>(dW, rs, nrows, nb, dX, K, dY0, nrows); });
        float u1 = tgraph(st, [&]{ q8r_t2_cmp<4, RPW, MB, NC, true ><<<grid, 128, 0, st>>>(dW, rs, nrows, nb, dX, K, dY1, nrows); });
        std::vector<float> o0(NC*nrows), o1(NC*nrows);
        CK(cudaMemcpy(o0.data(), dY0, NC*nrows*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o1.data(), dY1, NC*nrows*4, cudaMemcpyDeviceToHost));
        float me = 0.f; for (size_t i = 0; i < o0.size(); ++i) me = fmaxf(me, fabsf(o0[i] - o1[i]));
        printf("  NC=%d: I2F %6.2f us vs 0x4B000000 %6.2f us  (max_diff=%.2e)\n", NC, u0, u1, me);
    };
    run(std::integral_constant<int,1>{}, std::integral_constant<int,8>{}, std::integral_constant<int,6>{});
    run(std::integral_constant<int,2>{}, std::integral_constant<int,8>{}, std::integral_constant<int,6>{});
    run(std::integral_constant<int,3>{}, std::integral_constant<int,4>{}, std::integral_constant<int,4>{});
    return 0;
}
