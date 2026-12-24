// In-kernel exchange between the two cards through pinned host memory: today's protocol (data, fence, flags, read) against
// self-validating data: every float4 carries 3 floats and the number of the exchange, the reader polls the data itself.
// No fence, no flags, writes and reads overlap. A 16-byte store of one thread is one piece on the bus.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){printf("CUDA %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
static const int MAXN = 8192;
static const size_t SLOT = MAXN*8 + 4096;
__device__ __forceinline__ float4 ld_cv(const float4 * p) {
    float4 r; asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w) : "l"(p)); return r;
}
// polls one float4 until its last word is the wanted tag (loop in asm: nvcc 11.8 drops a C loop around the load)
__device__ __forceinline__ float4 ld_tag(const float4 * p, const int t) {
    float4 r;
    asm volatile("{\n .reg .pred q;\n .reg .b32 a0, a1, a2, a3;\nPOLL:\n ld.volatile.global.v4.b32 {a0, a1, a2, a3}, [%3];\n setp.ne.s32 q, a3, %4;\n @q bra POLL;\n mov.b32 %0, a0;\n mov.b32 %1, a1;\n mov.b32 %2, a2;\n}" : "=f"(r.x),"=f"(r.y),"=f"(r.z) : "l"(p), "r"(t));
    r.w = 0.0f; return r;
}
template <int P> __global__ void k_ar(char * hown, const char * hpeer, float * x, int n, int t0, int iters) {
    const int tid = threadIdx.x, n4 = n/4, n3 = (n + 2)/3;
    for (int t = t0; t < t0 + iters; ++t) {
        const int s = t & 1;
        float4 * o = (float4 *) (hown + s*SLOT);
        const float4 * p = (const float4 *) (hpeer + s*SLOT);
        if (P == 0) {
            float4 * x4 = (float4 *) x;
            for (int i = tid; i < n4; i += blockDim.x) o[i] = x4[i];
            __threadfence_system(); __syncthreads();
            if (tid < 4) {
                *(volatile int *) (hown + s*SLOT + MAXN*8 + tid*64) = t;
                __threadfence_system();
                while (*(const volatile int *) (hpeer + s*SLOT + MAXN*8 + tid*64) != t) {}
            }
            __syncthreads();
            for (int i = tid; i < n4; i += blockDim.x) { float4 a = x4[i], b = ld_cv(p + i); a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; x4[i] = a; }
        } else if (P == 3 || P == 4) { // a flag per warp and pass: 128 floats each (P 4: two warps share the work of one flag poll later)
            float4 * x4 = (float4 *) x; const int lane = tid & 31, warp = tid >> 5;
            for (int i = tid; i < n4; i += blockDim.x) o[i] = x4[i];
            __threadfence_system();
            if (lane == 0) *(volatile int *) (hown + s*SLOT + MAXN*8 + warp*(P == 3 ? 64 : 4)) = t;
            if (lane == 0) while (*(const volatile int *) (hpeer + s*SLOT + MAXN*8 + warp*(P == 3 ? 64 : 4)) != t) {}
            const int go = __shfl_sync(0xffffffff, t, 0);
            if (go == t) for (int i = tid; i < n4; i += blockDim.x) { float4 a = x4[i], b = ld_cv(p + i); a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; x4[i] = a; }
        } else {
            for (int i = tid; i < n3; i += blockDim.x) {
                const int j = 3*i;
                o[i] = make_float4(x[j], j + 1 < n ? x[j + 1] : 0.0f, j + 2 < n ? x[j + 2] : 0.0f, __int_as_float(t));
            }
            if (P == 2) __threadfence_system();
            for (int i = tid; i < n3; i += blockDim.x) {
                const int j = 3*i;
                const float4 b = ld_tag(p + i, t);
                x[j] += b.x; if (j + 1 < n) x[j + 1] += b.y; if (j + 2 < n) x[j + 2] += b.z;
            }
        }
        __syncthreads();
    }
}
int main() {
    char * h[2]; float * x[2]; cudaEvent_t e0[2], e1[2];
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d));
        CK(cudaHostAlloc((void **) &h[d], 2*SLOT, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaMalloc(&x[d], MAXN*4));
        CK(cudaEventCreate(&e0[d])); CK(cudaEventCreate(&e1[d]));
    }
    const char * nm[5] = {"flags", "tagged", "tag+fence", "warp flag", "warp flag 4B"};
    for (int bs : {512, 1024}) for (int n : {256, 1024, 2048, 4096, 8192}) for (int mode = 0; mode < 2; ++mode) for (int P = 0; P < 5; ++P) {
        const int iters = mode ? 500 : 4000; double best[2] = {1e9, 1e9}; int bad = 0;
        for (int rep = 0; rep < 4; ++rep) {
            std::vector<float> v(n), r(n); std::vector<float> in[2];
            for (int d = 0; d < 2; ++d) { memset(h[d], 0, 2*SLOT); for (auto & f : v) f = (float) (rand() % 7 - 3)*1e-3f; in[d] = v; CK(cudaSetDevice(d)); CK(cudaMemcpy(x[d], v.data(), n*4, cudaMemcpyHostToDevice)); }
            auto run = [&](int d, int t0, int it) { CK(cudaSetDevice(d)); if (P == 0) k_ar<0><<<1, bs>>>(h[d], h[1-d], x[d], n, t0, it); if (P == 1) k_ar<1><<<1, bs>>>(h[d], h[1-d], x[d], n, t0, it); if (P == 2) k_ar<2><<<1, bs>>>(h[d], h[1-d], x[d], n, t0, it); if (P == 3) k_ar<3><<<1, bs>>>(h[d], h[1-d], x[d], n, t0, it); if (P == 4) k_ar<4><<<1, bs>>>(h[d], h[1-d], x[d], n, t0, it); };
            // the first exchange alone, checked
            for (int d = 0; d < 2; ++d) run(d, 1, 1);
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMemcpy(r.data(), x[d], n*4, cudaMemcpyDeviceToHost)); for (int i = 0; i < n; ++i) bad += r[i] != in[0][i] + in[1][i]; CK(cudaMemset(x[d], 0, n*4)); }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaEventRecord(e0[d])); }
            if (mode == 0) for (int d = 0; d < 2; ++d) run(d, 2, iters); else for (int i = 0; i < iters; ++i) for (int d = 0; d < 2; ++d) run(d, 2 + i, 1);
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaEventRecord(e1[d])); CK(cudaDeviceSynchronize()); }
            for (int d = 0; d < 2; ++d) { float ms; CK(cudaEventElapsedTime(&ms, e0[d], e1[d])); best[d] = std::min(best[d], ms*1e3/iters); }
        }
        printf("bs %4d n %4d %-7s %-9s K40m %6.2f K40c %6.2f us  bad %d\n", bs, n, mode ? "launch" : "loop", nm[P], best[0], best[1], bad); fflush(stdout);
    }
}
