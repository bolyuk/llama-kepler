// A7: who sends the partial result of an AllReduce to the host: the consumer (today) or the kernel that produces it.
// Two cards, a captured graph of NP pairs producer + consumer per card. The producer has the write pattern of the dense q8r
// kernel: 2 blocks per SMX, groups of 2 rows x NC tokens written as they finish, here after a delay instead of the GEMV.
//   mode 0  producer -> device; consumer copies to the host, flags, waits, reads (production)
//   mode 1  producer -> device + host; consumer flags, waits, reads
//   mode 2  producer -> device + host, its last block sets the flags; consumer waits, reads
//   mode 3  as 1, but every block collects its rows and sends them in one go at its end
//   mode 4  as 2 with the collected rows of 3
//   mode 5  consumer copies and flags as today, but nothing waits (floor: no exchange at all)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){printf("CUDA %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
static const int NE = 2048, NF = 4, FI = 16, MAXN = 4*NE;
static const size_t SLOT = MAXN*4 + 512;
struct args { char * mine; const char * other; float * x, * y; int * ctr; int nc, mode, spin; };
__device__ __forceinline__ float4 ld_cv(const float4 * p) { float4 r; asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ int * flag(char * h, int s, int f) { return (int *) (h + s*SLOT + MAXN*4) + f*FI; }
template <int M> __global__ void __launch_bounds__(512, 2) prod(const args a) {
    __shared__ float col[4][128];
    const int tid = threadIdx.x, t = *(volatile int *) a.ctr + 1, s = t & 1;
    float * h = (float *) (a.mine + s*SLOT);
    int n = 0;
    for (int g = blockIdx.x; g < NE/2; g += gridDim.x, ++n) {
        const unsigned c0 = clock(); while ((unsigned) clock() - c0 < (unsigned) a.spin) {}
        __syncthreads();
        if (tid < 2*a.nc) {
            const int c = tid/2, row = g*2 + (tid & 1);
            const float v = a.y[c*NE + row]*0.5f + 0.001f*(row & 7) + c;
            a.x[c*NE + row] = v;
            if (M == 1 || M == 2) h[c*NE + row] = v;
            if (M == 3 || M == 4) col[c][2*n + (tid & 1)] = v;
        }
    }
    if (M == 3 || M == 4) {
        __syncthreads();
        const int c = tid/64, i = tid % 64; // up to 128 rows per block: pairs
        if (c < a.nc && i < n) ((float2 *) h)[c*(NE/2) + blockIdx.x + i*gridDim.x] = make_float2(col[c][2*i], col[c][2*i + 1]);
    }
    if (M == 2 || M == 4) {
        __threadfence_system(); __syncthreads();
        if (tid == 0) {
            if (atomicAdd(a.ctr + 1, 1) == (int) gridDim.x - 1) {
                a.ctr[1] = 0;
                __threadfence();
                for (int f = 0; f < NF; ++f) *(volatile int *) flag(a.mine, s, f) = t;
                __threadfence_system();
            }
        }
    }
}
template <int M> __global__ void __launch_bounds__(512, 2) cons(const args a) {
    const int tid = threadIdx.x, c = blockIdx.x, t = *(volatile int *) a.ctr + 1, s = t & 1, i4 = c*(NE/4) + tid;
    float4 v = ((const float4 *) a.x)[i4];
    if (M == 0 || M == 5) { ((float4 *) (a.mine + s*SLOT))[i4] = v; __threadfence_system(); __syncthreads(); }
    if (tid < NF) {
        if ((M == 0 || M == 1 || M == 3 || M == 5) && tid % (int) gridDim.x == c) *(volatile int *) flag(a.mine, s, tid) = t;
        if (M != 2 && M != 4) __threadfence_system();
        if (M != 5) while (*(const volatile int *) flag((char *) a.other, s, tid) != t) {}
    }
    __syncthreads();
    const float4 o = ld_cv((const float4 *) (a.other + s*SLOT) + i4);
    v.x += o.x; v.y += o.y; v.z += o.z; v.w += o.w;
    ((float4 *) a.y)[i4] = v;
    __syncthreads();
    if (tid == 0) { __threadfence(); if (atomicAdd(a.ctr + 2, 1) == (int) gridDim.x - 1) { a.ctr[2] = 0; a.ctr[0] = t; __threadfence(); } }
}
typedef void (*kf_t)(const args);
static kf_t PK[6] = { prod<0>, prod<1>, prod<2>, prod<3>, prod<4>, prod<0> }, CKN[6] = { cons<0>, cons<1>, cons<2>, cons<3>, cons<4>, cons<5> };
int main() {
    const int NP = 100; char * h[2]; float * x[2], * y[2]; int * ctr[2]; cudaStream_t st[2]; int nsm[2];
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d)); cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, d)); nsm[d] = p.multiProcessorCount;
        CK(cudaHostAlloc((void **) &h[d], 2*SLOT, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaMalloc(&x[d], MAXN*4)); CK(cudaMalloc(&y[d], MAXN*4)); CK(cudaMalloc(&ctr[d], 64)); CK(cudaStreamCreate(&st[d]));
    }
    for (int nc = 1; nc <= 3; ++nc) for (int spin : { 100, 700 }) {
        printf("%d tokens, spin %d\n", nc, spin); double base = 0;
        for (int mode : { 5, 0, 1, 2, 3, 4, 0 }) {
            cudaGraphExec_t ge[2]; cudaGraph_t gr[2];
            memset(h[0], 0, 2*SLOT); memset(h[1], 0, 2*SLOT);
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d)); CK(cudaMemset(ctr[d], 0, 64)); CK(cudaMemset(y[d], 0, MAXN*4)); CK(cudaDeviceSynchronize());
                args a = { h[d], h[1 - d], x[d], y[d], ctr[d], nc, mode, spin };
                CK(cudaStreamBeginCapture(st[d], cudaStreamCaptureModeRelaxed));
                for (int i = 0; i < NP; ++i) { PK[mode]<<<2*nsm[d], 512, 0, st[d]>>>(a); CKN[mode]<<<nc, 512, 0, st[d]>>>(a); }
                CK(cudaStreamEndCapture(st[d], &gr[d])); CK(cudaGraphInstantiate(&ge[d], gr[d], nullptr, nullptr, 0));
            }
            double best = 1e9, el[2] = {};
            for (int r = 0; r < 12; ++r) {
                cudaEvent_t e0[2], e1[2];
                for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaEventCreate(&e0[d])); CK(cudaEventCreate(&e1[d])); CK(cudaEventRecord(e0[d], st[d])); CK(cudaGraphLaunch(ge[d], st[d])); CK(cudaEventRecord(e1[d], st[d])); }
                double m = 0;
                for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaEventSynchronize(e1[d])); float ms; CK(cudaEventElapsedTime(&ms, e0[d], e1[d])); el[d] = ms; m = std::max(m, (double) ms); CK(cudaEventDestroy(e0[d])); CK(cudaEventDestroy(e1[d])); }
                if (r > 1) best = std::min(best, m);
            }
            unsigned long long hs[2]; static float buf[MAXN];
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMemcpy(buf, y[d], nc*NE*4, cudaMemcpyDeviceToHost)); hs[d] = 1469598103934665603ull; for (int i = 0; i < nc*NE; ++i) { hs[d] ^= *(unsigned *) &buf[i]; hs[d] *= 1099511628211ull; } }
            const double us = best*1000/NP; if (mode == 5) base = us;
            printf("  mode %d  %7.2f us per pair, %+6.2f over the floor  %s %016llx\n", mode, us, us - base, hs[0] == hs[1] ? "same" : "DIFFER", hs[0]); fflush(stdout);
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaGraphExecDestroy(ge[d])); CK(cudaGraphDestroy(gr[d])); }
        }
    }
}
