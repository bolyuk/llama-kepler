// Benchmark 1-flag vs 8-flag, BF16/FP16 half-wire AllReduce, and LL32-BF16 on 2x K40 (K40m x16 + K40c x4).
// build: /opt/llm/cuda-11.8/bin/nvcc -O3 -std=c++17 -arch=sm_35 -o arll2 arll2.cu
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr int STRIDE = 16;

static __device__ __forceinline__ float4 ld_cv_f4(const float4 * p) {
    float4 r;
    asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}
static __device__ __forceinline__ uint2 ld_cv_u2(const uint2 * p) {
    uint2 r;
    asm volatile("ld.global.cv.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}
static __device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t * p) {
    uint32_t r;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
static __device__ __forceinline__ void st_wt_u32(uint32_t * p, uint32_t v) {
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(p), "r"(v));
}

// Fast IEEE round-to-nearest-even F32 -> BF16 (16-bit, EXACT same dynamic range as F32: +-3.4e38, zero overflow ever!)
static __device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t r = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + r) >> 16);
}
static __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}
static __device__ __forceinline__ uint2 f4_to_bf16x4(float4 v) {
    uint32_t a = (uint32_t)f32_to_bf16(v.x) | ((uint32_t)f32_to_bf16(v.y) << 16);
    uint32_t b = (uint32_t)f32_to_bf16(v.z) | ((uint32_t)f32_to_bf16(v.w) << 16);
    return make_uint2(a, b);
}
static __device__ __forceinline__ float4 bf16x4_to_f4(uint2 p) {
    return make_float4(
        bf16_to_f32((uint16_t)(p.x & 0xFFFFu)), bf16_to_f32((uint16_t)(p.x >> 16)),
        bf16_to_f32((uint16_t)(p.y & 0xFFFFu)), bf16_to_f32((uint16_t)(p.y >> 16)));
}
static __device__ __forceinline__ uint2 f4_to_fp16x4(float4 v) {
    uint32_t a = (uint32_t)__half_as_ushort(__float2half(v.x)) | ((uint32_t)__half_as_ushort(__float2half(v.y)) << 16);
    uint32_t b = (uint32_t)__half_as_ushort(__float2half(v.z)) | ((uint32_t)__half_as_ushort(__float2half(v.w)) << 16);
    return make_uint2(a, b);
}
static __device__ __forceinline__ float4 fp16x4_to_f4(uint2 p) {
    return make_float4(
        __half2float(__ushort_as_half((uint16_t)(p.x & 0xFFFFu))), __half2float(__ushort_as_half((uint16_t)(p.x >> 16))),
        __half2float(__ushort_as_half((uint16_t)(p.y & 0xFFFFu))), __half2float(__ushort_as_half((uint16_t)(p.y >> 16))));
}

// 1. F32 + flag_cv with NFLAGS (1 vs 8)
template <int NFLAGS>
__global__ void ar_f32_cv(const float * send, float * recv, float * hmine, const float * hother, int count,
                          int * amine, const int * aother, int token) {
    const int slot = token & 1;
    hmine += slot * count; hother += slot * count;
    amine += slot * NFLAGS * STRIDE; aother += slot * NFLAGS * STRIDE;
    const int gt = blockIdx.x * blockDim.x + threadIdx.x, gn = gridDim.x * blockDim.x, nv = count / 4;
    for (int i = gt; i < nv; i += gn) {
        ((float4 *) hmine)[i] = ((const float4 *) send)[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < NFLAGS) {
        if (threadIdx.x % gridDim.x == blockIdx.x) {
            *(volatile int *) (amine + threadIdx.x * STRIDE) = token;
        }
        __threadfence_system();
        while (*(const volatile int *) (aother + threadIdx.x * STRIDE) != token) { }
    }
    __syncthreads();
    for (int i = gt; i < nv; i += gn) {
        const float4 o = ld_cv_f4((const float4 *) hother + i);
        const float4 m = ((const float4 *) send)[i];
        ((float4 *) recv)[i] = make_float4(m.x + o.x, m.y + o.y, m.z + o.z, m.w + o.w);
    }
}

// 2. BF16/FP16 half-wire + flag_cv (HALF the PCIe bytes on K40c x4!)
template <bool USE_FP16, int NFLAGS>
__global__ void ar_16_cv(const float * send, float * recv, uint2 * hmine, const uint2 * hother, int count,
                         int * amine, const int * aother, int token) {
    const int nv = count / 4;
    const int slot = token & 1;
    hmine += slot * nv; hother += slot * nv;
    amine += slot * NFLAGS * STRIDE; aother += slot * NFLAGS * STRIDE;
    const int gt = blockIdx.x * blockDim.x + threadIdx.x, gn = gridDim.x * blockDim.x;
    for (int i = gt; i < nv; i += gn) {
        const float4 m = ((const float4 *) send)[i];
        hmine[i] = USE_FP16 ? f4_to_fp16x4(m) : f4_to_bf16x4(m);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < NFLAGS) {
        if (threadIdx.x % gridDim.x == blockIdx.x) {
            *(volatile int *) (amine + threadIdx.x * STRIDE) = token;
        }
        __threadfence_system();
        while (*(const volatile int *) (aother + threadIdx.x * STRIDE) != token) { }
    }
    __syncthreads();
    for (int i = gt; i < nv; i += gn) {
        const uint2 raw = ld_cv_u2(hother + i);
        const float4 o = USE_FP16 ? fp16x4_to_f4(raw) : bf16x4_to_f4(raw);
        const float4 m = ((const float4 *) send)[i];
        ((float4 *) recv)[i] = make_float4(m.x + o.x, m.y + o.y, m.z + o.z, m.w + o.w);
    }
}

// 3. LL-32 BF16: 4-byte atomic {bf16_val (lo16), token (hi16)} -> SAME wire bytes as F32, ZERO flags, ZERO fences, 1 round trip!
__global__ void ar_ll32_bf16(const float * send, float * recv, uint32_t * hmine, const uint32_t * hother, int count, int token) {
    const int slot = token & 1;
    hmine += (size_t) slot * count; hother += (size_t) slot * count;
    const uint32_t tok16 = ((uint32_t)(token & 0xFFFF)) << 16;
    const int gt = blockIdx.x * blockDim.x + threadIdx.x, gn = gridDim.x * blockDim.x;
    for (int i = gt; i < count; i += gn) {
        st_wt_u32(hmine + i, tok16 | (uint32_t)f32_to_bf16(send[i]));
    }
    for (int i = gt; i < count; i += gn) {
        uint32_t pkg;
        do {
            pkg = ld_cv_u32(hother + i);
        } while ((pkg & 0xFFFF0000u) != tok16);
        recv[i] = send[i] + bf16_to_f32((uint16_t)(pkg & 0xFFFFu));
    }
}

struct gdev_t { cudaStream_t s; float * send, * recv; cudaGraphExec_t ge = nullptr; };

int main() {
    const int MAXN = 8192, ITER = 300;
    void * hbuf[2]; int * harr[2];
    for (int d = 0; d < 2; ++d) {
        CK(cudaHostAlloc(&hbuf[d], (size_t) 2 * MAXN * 8, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc((void **) &harr[d], 64 * 64, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(hbuf[d], 0, (size_t) 2 * MAXN * 8);
        memset(harr[d], 0, 64 * 64);
    }
    gdev_t dv[2];
    std::vector<float> h0(MAXN), h1(MAXN);
    for (int i = 0; i < MAXN; ++i) { h0[i] = (i % 100 - 50) * 0.1f; h1[i] = (50 - (i % 73)) * 0.1f; }
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d)); CK(cudaStreamCreateWithFlags(&dv[d].s, cudaStreamNonBlocking));
        CK(cudaMalloc(&dv[d].send, 4 * MAXN)); CK(cudaMalloc(&dv[d].recv, 4 * MAXN));
        CK(cudaMemcpy(dv[d].send, d ? h1.data() : h0.data(), 4 * MAXN, cudaMemcpyHostToDevice));
    }
    int token = 1;
    auto run = [&](const char * name, int N, auto launch) {
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMemset(dv[d].recv, 0, 4 * N)); }
        double best = 1e9;
        for (int rep = 0; rep < 5; ++rep) {
            token += ITER;
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d)); cudaGraph_t g;
                CK(cudaStreamBeginCapture(dv[d].s, cudaStreamCaptureModeRelaxed));
                for (int it = 0; it < ITER; ++it) launch(d, token + it);
                CK(cudaStreamEndCapture(dv[d].s, &g));
                if (dv[d].ge) cudaGraphExecDestroy(dv[d].ge);
                CK(cudaGraphInstantiate(&dv[d].ge, g, nullptr, nullptr, 0));
                cudaGraphDestroy(g);
            }
            auto t0 = std::chrono::steady_clock::now();
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaGraphLaunch(dv[d].ge, dv[d].s)); }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(dv[d].s)); }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / ITER;
            if (rep > 0 && us < best) best = us;
        }
        std::vector<float> r0(N), r1(N);
        CK(cudaSetDevice(0)); CK(cudaMemcpy(r0.data(), dv[0].recv, 4 * N, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(1)); CK(cudaMemcpy(r1.data(), dv[1].recv, 4 * N, cudaMemcpyDeviceToHost));
        float md = 0;
        for (int i = 0; i < N; ++i) {
            const float e = h0[i] + h1[i];
            md = fmaxf(md, fmaxf(fabsf(r0[i] - e), fabsf(r1[i] - e)));
        }
        printf("%-32s %7.2f us/AR  maxdiff=%.2e\n", name, best, md);
    };

    for (int N : {2048, 4096, 6144}) {
        const int ntok = N / 2048;
        printf("\n=== N = %d (%d tok, F32=%d KB, 16b=%d KB) ===\n", N, ntok, N*4/1024, N*2/1024);
        run("f32_cv  8-flag NB=ntok NT=512", N, [&](int d, int tok) {
            ar_f32_cv<8><<<ntok, 512, 0, dv[d].s>>>(dv[d].send, dv[d].recv, (float*)hbuf[d], (float*)hbuf[1-d], N, harr[d], harr[1-d], tok);
        });
        run("f32_cv  1-flag NB=1    NT=512", N, [&](int d, int tok) {
            ar_f32_cv<1><<<1, 512, 0, dv[d].s>>>(dv[d].send, dv[d].recv, (float*)hbuf[d], (float*)hbuf[1-d], N, harr[d], harr[1-d], tok);
        });
        run("bf16_cv 8-flag NB=ntok NT=512", N, [&](int d, int tok) {
            ar_16_cv<false, 8><<<ntok, 512, 0, dv[d].s>>>(dv[d].send, dv[d].recv, (uint2*)hbuf[d], (uint2*)hbuf[1-d], N, harr[d], harr[1-d], tok);
        });
        run("bf16_cv 1-flag NB=1    NT=512", N, [&](int d, int tok) {
            ar_16_cv<false, 1><<<1, 512, 0, dv[d].s>>>(dv[d].send, dv[d].recv, (uint2*)hbuf[d], (uint2*)hbuf[1-d], N, harr[d], harr[1-d], tok);
        });
        run("fp16_cv 1-flag NB=1    NT=512", N, [&](int d, int tok) {
            ar_16_cv<true, 1><<<1, 512, 0, dv[d].s>>>(dv[d].send, dv[d].recv, (uint2*)hbuf[d], (uint2*)hbuf[1-d], N, harr[d], harr[1-d], tok);
        });
        run("ll32_bf16      NB=ntok NT=512", N, [&](int d, int tok) {
            ar_ll32_bf16<<<ntok, 512, 0, dv[d].s>>>(dv[d].send, dv[d].recv, (uint32_t*)hbuf[d], (uint32_t*)hbuf[1-d], N, tok);
        });
    }
    return 0;
}
