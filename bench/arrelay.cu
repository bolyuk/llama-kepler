// AllReduce of N floats between two GPUs without P2P: (A) current scheme, peer reads the partial from pinned host
// memory; (B) CPU relay: GPU writes partial+flag to pinned host memory, a spinning host thread copies it into the
// peer's device memory through a gdrdrv BAR1 mapping (WC stores), the peer polls its local memory. No PCIe reads.
// Both modes run the same in-kernel loop of ITER ARs (1 block), so us/AR = kernel time / ITER.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <atomic>
#include <immintrin.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "gdrapi.h"
#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){printf("CUDA %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
static const int MAXN = 4096;                 // floats per slot
static const size_t SLOT = MAXN * 4 + 256;    // data + flag line
static const size_t DSZ = 1 << 20;            // device recv area (2 slots), 64 KB aligned

// one AR region: 2 parity slots, each [data MAXN floats][flag at +MAXN*4]
__device__ __forceinline__ volatile unsigned *flagp(char *base, int s) { return (volatile unsigned *)(base + s * SLOT + MAXN * 4); }
__device__ __forceinline__ float *datap(char *base, int s) { return (float *)(base + s * SLOT); }

// mode A: write own part to own host slot, flag; spin on the peer's host flag; read the peer's part from host
__global__ void k_ar_host(char *hown, char *hpeer, float *x, int n, int iters, unsigned *out_fail) {
    int fail = 0;
    for (int t = 1; t <= iters; ++t) {
        int s = t & 1;
        for (int i = threadIdx.x; i < n; i += blockDim.x) datap(hown, s)[i] = x[i] + t;
        __threadfence_system(); __syncthreads();
        if (threadIdx.x == 0) { *flagp(hown, s) = t; __threadfence_system();
            long long t0 = clock64(); while (*flagp(hpeer, s) != (unsigned)t) if (clock64() - t0 > 2000000000LL) { fail = 1; break; } }
        __syncthreads();
        float acc = 0.f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) acc += ((volatile float *)datap(hpeer, s))[i];
        if (acc == -1.2345f) x[0] = acc;
        __syncthreads();
        if (fail) break;
    }
    if (threadIdx.x == 0) *out_fail = fail;
}
// mode B: write own part to own host slot + flag; spin on the LOCAL device slot the CPU fills
__global__ void k_ar_relay(char *hown, char *dlocal, float *x, int n, int iters, unsigned *out_fail) {
    int fail = 0;
    for (int t = 1; t <= iters; ++t) {
        int s = t & 1;
        for (int i = threadIdx.x; i < n; i += blockDim.x) datap(hown, s)[i] = x[i] + t;
        __threadfence_system(); __syncthreads();
        if (threadIdx.x == 0) { *flagp(hown, s) = t; __threadfence_system();
            long long t0 = clock64(); while (*flagp(dlocal, s) != (unsigned)t) if (clock64() - t0 > 2000000000LL) { fail = 1; break; } }
        __syncthreads();
        float acc = 0.f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) acc += ((volatile float *)datap(dlocal, s))[i];
        if (acc == -1.2345f) x[0] = acc;
        __syncthreads();
        if (fail) break;
    }
    if (threadIdx.x == 0) *out_fail = fail;
}

static void wc_copy(void *dst, const void *src, size_t n) { // 16 B streaming stores into the WC mapping
    __m128i *d = (__m128i *)dst; const __m128i *s = (const __m128i *)src;
    for (size_t i = 0; i < n / 16; ++i) _mm_stream_si128(d + i, _mm_load_si128(s + i));
}

int main(int argc, char **argv) {
    int iters = 2000;
    char *h[2]; void *dx[2]; unsigned *fl[2];
    CUdeviceptr drecv[2]; void *rawd[2]; char *mrecv[2]; gdr_mh_t mh[2];
    gdr_t g = gdr_open(); if (!g) { printf("gdr_open failed\n"); return 1; }
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d)); CK(cudaFree(0));
        CK(cudaHostAlloc((void **)&h[d], 2 * SLOT, cudaHostAllocMapped | cudaHostAllocPortable)); memset(h[d], 0, 2 * SLOT);
        CK(cudaMalloc(&dx[d], MAXN * 4)); CK(cudaMemset(dx[d], 0, MAXN * 4));
        CK(cudaMallocManaged(&fl[d], 4));
        CK(cudaMalloc(&rawd[d], DSZ + 65536)); drecv[d] = ((CUdeviceptr)rawd[d] + 65535) & ~(CUdeviceptr)65535;
        CK(cudaMemset(rawd[d], 0, DSZ + 65536)); CK(cudaDeviceSynchronize());
        unsigned one = 1; cuPointerSetAttribute(&one, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, drecv[d]);
        if (gdr_pin_buffer(g, drecv[d], DSZ, 0, 0, &mh[d]) || gdr_map(g, mh[d], (void **)&mrecv[d], DSZ)) { printf("gdr pin/map failed\n"); return 1; }
    }
    char *hd[2]; for (int d = 0; d < 2; ++d) CK(cudaHostGetDevicePointer((void **)&hd[d], h[d], 0));
    for (int n : {0, 512, 2048, 4096}) {
        for (int mode = 0; mode < 2; ++mode) {
            for (int d = 0; d < 2; ++d) { memset(h[d], 0, 2 * SLOT); CK(cudaSetDevice(d)); CK(cudaMemset(rawd[d], 0, DSZ + 65536)); CK(cudaDeviceSynchronize()); }
            std::atomic<bool> stop{false};
            std::thread relay;
            if (mode == 1) relay = std::thread([&] {
                unsigned seen[2] = {0, 0};
                const size_t bytes = ((size_t)n * 4 + 15) & ~(size_t)15;
                while (!stop.load(std::memory_order_relaxed)) {
                    for (int d = 0; d < 2; ++d) {
                        int s = (seen[d] + 1) & 1;
                        volatile unsigned *f = (volatile unsigned *)(h[d] + s * SLOT + MAXN * 4);
                        unsigned v = *f;
                        if (v == seen[d] + 1) {
                            char *dst = mrecv[1 - d] + s * SLOT;
                            if (bytes) wc_copy(dst, h[d] + s * SLOT, bytes);
                            _mm_sfence();
                            *(volatile unsigned *)(dst + MAXN * 4) = v;
                            _mm_sfence();
                            seen[d] = v;
                        }
                    }
                }
            });
            cudaEvent_t e0, e1; CK(cudaSetDevice(0)); CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            for (int d = 1; d >= 0; --d) {
                CK(cudaSetDevice(d));
                if (d == 0) CK(cudaEventRecord(e0));
                if (mode == 0) k_ar_host<<<1, 256>>>(hd[d], hd[1 - d], (float *)dx[d], n, iters, fl[d]);
                else k_ar_relay<<<1, 256>>>(hd[d], (char *)drecv[d], (float *)dx[d], n, iters, fl[d]);
                if (d == 0) CK(cudaEventRecord(e1));
            }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
            stop = true; if (relay.joinable()) relay.join();
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            printf("%-12s n=%4d  %6.2f us/AR  fail %u/%u\n", mode ? "cpu-relay" : "host-read", n, ms * 1000 / iters, fl[0][0], fl[1][0]);
        }
    }
    return 0;
}
