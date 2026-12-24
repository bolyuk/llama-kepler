// In-kernel exchange latency between the two cards through pinned host memory, for small payloads.
// Every iteration: store n floats (float4) to the own slot, fence, 4 flags, wait for the peer, read n floats with ld.cv.
// mode 0 = one kernel looping (1 block), mode 1 = one kernel per exchange (launch boundary included).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){printf("CUDA %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
static const int MAXN = 4096;
static const size_t SLOT = MAXN*4 + 512;
__device__ __forceinline__ float4 ld_cv(const float4 * p) {
    float4 r; asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w) : "l"(p)); return r;
}
__global__ void k_ar(char * hown, const char * hpeer, float4 * x, int n, int t0, int iters) {
    const int tid = threadIdx.x, n4 = n/4;
    for (int t = t0; t < t0 + iters; ++t) {
        const int s = t & 1;
        float4 * o = (float4 *) (hown + s*SLOT);
        const float4 * p = (const float4 *) (hpeer + s*SLOT);
        for (int i = tid; i < n4; i += blockDim.x) o[i] = x[i];
        __threadfence_system(); __syncthreads();
        if (tid < 4) {
            *(volatile int *) (hown + s*SLOT + MAXN*4 + tid*64) = t;
            __threadfence_system();
            while (*(const volatile int *) (hpeer + s*SLOT + MAXN*4 + tid*64) != t) {}
        }
        __syncthreads();
        for (int i = tid; i < n4; i += blockDim.x) { float4 a = x[i], b = ld_cv(p + i); a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; x[i] = a; }
        __syncthreads();
    }
}
int main() {
    char * h[2]; float4 * x[2]; cudaEvent_t e0[2], e1[2];
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d));
        CK(cudaHostAlloc((void **) &h[d], 2*SLOT, cudaHostAllocMapped | cudaHostAllocPortable | (getenv("WC") ? cudaHostAllocWriteCombined : 0)));
        CK(cudaMalloc(&x[d], MAXN*4)); CK(cudaMemset(x[d], 0, MAXN*4));
        CK(cudaEventCreate(&e0[d])); CK(cudaEventCreate(&e1[d]));
    }
    for (int bs : {256, 512})
    for (int n : {0, 16, 128, 256, 512, 1024, 2048, 4096}) for (int mode = 0; mode < 2; ++mode) {
        const int iters = mode ? 500 : 4000;
        double best[2] = {1e9, 1e9};
        for (int rep = 0; rep < 4; ++rep) {
            for (int d = 0; d < 2; ++d) memset(h[d], 0, 2*SLOT);
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaEventRecord(e0[d])); }
            if (mode == 0) {
                for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); k_ar<<<1, bs>>>(h[d], h[1-d], x[d], n, 1, iters); }
            } else {
                for (int i = 0; i < iters; ++i) for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); k_ar<<<1, bs>>>(h[d], h[1-d], x[d], n, 1 + i, 1); }
            }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaEventRecord(e1[d])); CK(cudaDeviceSynchronize()); }
            for (int d = 0; d < 2; ++d) { float ms; CK(cudaEventElapsedTime(&ms, e0[d], e1[d])); best[d] = std::min(best[d], ms*1e3/iters); }
        }
        printf("bs %d n %4d %-7s K40m %6.2f K40c %6.2f us\n", bs, n, mode ? "launch" : "loop", best[0], best[1]);
    }
}
