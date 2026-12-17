// Benchmark LL-style AllReduce variants vs current flag-based AllReduce on 2x K40 (K40m x16 + K40c x4).
// build: /opt/llm/cuda-11.8/bin/nvcc -O3 -std=c++17 -arch=sm_35 -o arll arll.cu
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr int STRIDE = 16; // 64 B per arrival flag

static __device__ __forceinline__ float4 ld_cv_f4(const float4 * p) {
    float4 r;
    asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}

static __device__ __forceinline__ uint64_t ld_cv_u64(const uint64_t * p) {
    uint64_t r;
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(r) : "l"(p));
    return r;
}

static __device__ __forceinline__ void st_wt_u64(uint64_t * p, uint64_t v) {
    asm volatile("st.global.wt.u64 [%0], %1;" :: "l"(p), "l"(v));
}

static __device__ __forceinline__ uint4 ld_cv_u4(const uint4 * p) {
    uint4 r;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

static __device__ __forceinline__ void st_wt_u4(uint4 * p, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// 1. Baseline (0046 protocol): float4 write, fence_sys, flag write, fence_sys, spin flags, fence_sys, float4 read
__global__ void ar_base(const float * send, float * recv, float * hmine, const float * hother, int count,
                        int * amine, const int * aother, int token) {
    const int slot = token & 1;
    hmine += slot * count; hother += slot * count;
    amine += slot * 8 * STRIDE; aother += slot * 8 * STRIDE;
    const int gt = blockIdx.x * blockDim.x + threadIdx.x, gn = gridDim.x * blockDim.x, nv = count / 4;
    for (int i = gt; i < nv; i += gn) {
        ((float4 *) hmine)[i] = ((const float4 *) send)[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < 8) {
        if (threadIdx.x % gridDim.x == blockIdx.x) {
            *(volatile int *) (amine + threadIdx.x * STRIDE) = token;
        }
        __threadfence_system();
        while (*(const volatile int *) (aother + threadIdx.x * STRIDE) != token) { }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = gt; i < nv; i += gn) {
        const float4 o = ((const float4 *) hother)[i];
        const float4 m = ((const float4 *) send)[i];
        ((float4 *) recv)[i] = make_float4(m.x + o.x, m.y + o.y, m.z + o.z, m.w + o.w);
    }
}

// 2. Flag-based with ld.cv (drops 3rd __threadfence_system after flag spin)
__global__ void ar_flag_cv(const float * send, float * recv, float * hmine, const float * hother, int count,
                           int * amine, const int * aother, int token) {
    const int slot = token & 1;
    hmine += slot * count; hother += slot * count;
    amine += slot * 8 * STRIDE; aother += slot * 8 * STRIDE;
    const int gt = blockIdx.x * blockDim.x + threadIdx.x, gn = gridDim.x * blockDim.x, nv = count / 4;
    for (int i = gt; i < nv; i += gn) {
        ((float4 *) hmine)[i] = ((const float4 *) send)[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < 8) {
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

// 3. LL-64: 8-byte atomic {float_bits, token} per float. 0 flags, 0 fences, 1 PCIe round trip, 2x wire bytes.
__global__ void ar_ll64(const float * send, float * recv, uint64_t * hmine, const uint64_t * hother, int count, int token) {
    const int slot = token & 1;
    hmine += (size_t) slot * count; hother += (size_t) slot * count;
    const uint64_t tok_hi = ((uint64_t)(uint32_t)token) << 32;
    const int gt = blockIdx.x * blockDim.x + threadIdx.x, gn = gridDim.x * blockDim.x;
    for (int i = gt; i < count; i += gn) {
        const uint32_t bits = __float_as_uint(send[i]);
        st_wt_u64(hmine + i, tok_hi | (uint64_t)bits);
    }
    for (int i = gt; i < count; i += gn) {
        uint64_t pkg;
        do {
            pkg = ld_cv_u64(hother + i);
        } while ((uint32_t)(pkg >> 32) != (uint32_t)token);
        const float o = __uint_as_float((uint32_t)pkg);
        recv[i] = send[i] + o;
    }
}

// 4. LL-128 (4 floats -> 16B + 4B? No, 32-byte or 16-byte aligned: pack 4 floats into 20B? Better: 16B = {f0,f1,f2,tok}
//    or 32B = {f0,f1,f2,f3, f4,f5,f6,tok} -> 1.14x wire bytes! Or 64B cacheline = 15 floats + 1 tok, or 16 floats in 2x32B).
//    Simplest power-of-2 aligned per-thread: 32B packet = 2 x uint4 = {f0, f1, f2, f3} + {f4, f5, f6, tok}? No, N=2048 isn't /7.
//    Wait: 4 floats + 1 flag = 20B (unaligned). What about 64B cacheline holding 8 floats? That's 2x.
//    What about 128B (2 cachelines = 32 u32) holding 28 floats + 4? No, N=2048 is power of 2!
//    For N = 2048: 16 floats (64B) + 1 flag (4B) = 68B? Wait: 16 floats = 1 warp/2!
//    Even cleaner: 32 floats (128B) + 1 flag line (or 16B = {f0,f1,f2,f3} with 1 flag every 16 floats in a 5th float4 = 80B = 1.25x bytes!).
//    Each 80-byte packet = 5 x uint4: 4 x float4 data (16 floats) + 1 x uint4 {tok, tok, tok, tok} written AFTER the 4 float4s!
//    Every 16 floats has its own inline flag (1.25x wire bytes, 16-byte aligned, 0 global flags, 0 cross-block sync!).
__global__ void ar_ll80(const float * send, float * recv, uint4 * hmine, const uint4 * hother, int count, int token) {
    const int n_pkt = count / 16; // 16 floats per 80-byte packet (5 x uint4)
    const int slot = token & 1;
    hmine  += (size_t) slot * n_pkt * 5;
    hother += (size_t) slot * n_pkt * 5;
    const int gt = blockIdx.x * blockDim.x + threadIdx.x, gn = gridDim.x * blockDim.x;
    const uint4 ftok = make_uint4((uint32_t)token, (uint32_t)token, (uint32_t)token, (uint32_t)token);
    for (int p = gt; p < n_pkt; p += gn) {
        const uint4 * s = (const uint4 *)(send + p * 16);
        uint4 * hm = hmine + p * 5;
        st_wt_u4(hm + 0, s[0]);
        st_wt_u4(hm + 1, s[1]);
        st_wt_u4(hm + 2, s[2]);
        st_wt_u4(hm + 3, s[3]);
    }
    __threadfence_system();
    for (int p = gt; p < n_pkt; p += gn) {
        st_wt_u4(hmine + p * 5 + 4, ftok);
    }
    for (int p = gt; p < n_pkt; p += gn) {
        const uint4 * ho = hother + p * 5;
        while (ld_cv_u4(ho + 4).x != (uint32_t)token) { }
        const float4 * s = (const float4 *)(send + p * 16);
        float4 * r = (float4 *)(recv + p * 16);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 o = ld_cv_f4((const float4 *)(ho + k));
            const float4 m = s[k];
            r[k] = make_float4(m.x + o.x, m.y + o.y, m.z + o.z, m.w + o.w);
        }
    }
}

struct gdev_t { cudaStream_t s; float * send, * recv; cudaGraphExec_t ge = nullptr; };

int main() {
    const int MAXN = 8192, ITER = 300;
    void * hbuf[2]; int * harr[2];
    for (int d = 0; d < 2; ++d) {
        CK(cudaHostAlloc(&hbuf[d], (size_t) 2 * MAXN * 16, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc((void **) &harr[d], 64 * 64, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(hbuf[d], 0, (size_t) 2 * MAXN * 16);
        memset(harr[d], 0, 64 * 64);
    }
    gdev_t dv[2];
    std::vector<float> h0(MAXN), h1(MAXN);
    for (int i = 0; i < MAXN; ++i) { h0[i] = i * 0.5f + 1.0f; h1[i] = 1000.0f - i * 0.25f; }
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d)); CK(cudaStreamCreateWithFlags(&dv[d].s, cudaStreamNonBlocking));
        CK(cudaMalloc(&dv[d].send, 4 * MAXN)); CK(cudaMalloc(&dv[d].recv, 4 * MAXN));
        CK(cudaMemcpy(dv[d].send, d ? h1.data() : h0.data(), 4 * MAXN, cudaMemcpyHostToDevice));
    }
    int token = 1;
    auto run = [&](const char * name, int N, auto launch) {
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CK(cudaMemset(dv[d].recv, 0, 4 * N));
        }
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
        int bad = 0;
        for (int i = 0; i < N; ++i) { const float e = h0[i] + h1[i]; bad += (r0[i] != e) || (r1[i] != e); }
        printf("%-34s %7.2f us/AR  %s\n", name, best, bad ? "MISMATCH" : "ok");
    };

    for (int N : {2048, 4096, 6144}) {
        const int ntok = N / 2048;
        printf("\n=== N = %d (%d tok, %d KB) ===\n", N, ntok, N * 4 / 1024);
        run("base    NB=ntok NT=512 (fused)", N, [&](int d, int tok) {
            ar_base<<<ntok, 512, 0, dv[d].s>>>(dv[d].send, dv[d].recv, (float*)hbuf[d], (float*)hbuf[1-d], N, harr[d], harr[1-d], tok);
        });
        run("base    NB=8    NT=128 (plain)", N, [&](int d, int tok) {
            ar_base<<<8, 128, 0, dv[d].s>>>(dv[d].send, dv[d].recv, (float*)hbuf[d], (float*)hbuf[1-d], N, harr[d], harr[1-d], tok);
        });
        run("flag_cv NB=ntok NT=512 (fused)", N, [&](int d, int tok) {
            ar_flag_cv<<<ntok, 512, 0, dv[d].s>>>(dv[d].send, dv[d].recv, (float*)hbuf[d], (float*)hbuf[1-d], N, harr[d], harr[1-d], tok);
        });
        run("flag_cv NB=8    NT=128 (plain)", N, [&](int d, int tok) {
            ar_flag_cv<<<8, 128, 0, dv[d].s>>>(dv[d].send, dv[d].recv, (float*)hbuf[d], (float*)hbuf[1-d], N, harr[d], harr[1-d], tok);
        });
        run("ll64    NB=ntok NT=512 (fused)", N, [&](int d, int tok) {
            ar_ll64<<<ntok, 512, 0, dv[d].s>>>(dv[d].send, dv[d].recv, (uint64_t*)hbuf[d], (uint64_t*)hbuf[1-d], N, tok);
        });
        run("ll64    NB=8    NT=128 (plain)", N, [&](int d, int tok) {
            ar_ll64<<<8, 128, 0, dv[d].s>>>(dv[d].send, dv[d].recv, (uint64_t*)hbuf[d], (uint64_t*)hbuf[1-d], N, tok);
        });
        run("ll80    NB=ntok NT=128", N, [&](int d, int tok) {
            ar_ll80<<<ntok, 128, 0, dv[d].s>>>(dv[d].send, dv[d].recv, (uint4*)hbuf[d], (uint4*)hbuf[1-d], N, tok);
        });
    }
    return 0;
}
