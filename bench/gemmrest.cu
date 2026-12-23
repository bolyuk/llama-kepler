// The 4 weight rows past 256 of a 260 x 8192 weight (transposed, float4 per k) times 1024 tokens, and the sum of the 8 parts of the split SGEMM.
// NT = tokens per warp, V = 1: a lane takes one k, V = 4: four k (float4 of B). usage: gemmrest [device]
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>

template <int NT, int V>
static __global__ void rest(const float * A, const int lda, const char * B, const long nb1b, char * dst, const long nb1, const int K, const int n_token) {
    const int lane = threadIdx.x & 31;
    for (int t0 = (blockIdx.x*(blockDim.x/32) + (threadIdx.x >> 5))*NT; t0 < n_token; t0 += gridDim.x*(blockDim.x/32)*NT) {
        float4 s[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) s[j] = make_float4(0, 0, 0, 0);
        const char * b0 = B + t0*nb1b + lane*4*V;
        const float * a0 = A + (long) lane*V*lda;
        for (int k = 0; k < K; k += 32*V) {
            float4 a[V];
#pragma unroll
            for (int v = 0; v < V; ++v) a[v] = __ldg((const float4 *) (a0 + v*lda));
            const char * bp = b0;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (V == 1) {
                    const float b = __ldg((const float *) bp);
                    s[j].x += a[0].x*b; s[j].y += a[0].y*b; s[j].z += a[0].z*b; s[j].w += a[0].w*b;
                } else {
                    const float4 b = __ldg((const float4 *) bp);
                    const float bb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
                    for (int v = 0; v < V; ++v) { s[j].x += a[v].x*bb[v]; s[j].y += a[v].y*bb[v]; s[j].z += a[v].z*bb[v]; s[j].w += a[v].w*bb[v]; }
                }
                bp += nb1b;
            }
            b0 += 128*V;
            a0 += 32*V*lda;
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            // reduce and scatter: lane l ends with row l % 4
            float2 u = (lane & 1) ? make_float2(s[j].y, s[j].w) : make_float2(s[j].x, s[j].z);
            const float2 w = (lane & 1) ? make_float2(s[j].x, s[j].z) : make_float2(s[j].y, s[j].w);
            u.x += __shfl_xor(w.x, 1); u.y += __shfl_xor(w.y, 1);
            float r = (lane & 2) ? u.y : u.x;
            r += __shfl_xor((lane & 2) ? u.x : u.y, 2);
            r += __shfl_xor(r, 4); r += __shfl_xor(r, 8); r += __shfl_xor(r, 16);
            if (lane < 4) ((float *) (dst + (t0 + j)*nb1))[lane] = r;
        }
    }
}
static __global__ void sum8(const float * P, char * dst, const int n_token, const long nb1) {
    const long part = (long) n_token*256;
    for (int t = blockIdx.x; t < n_token; t += gridDim.x) {
        const float4 * p = (const float4 *) (P + (long) t*256) + threadIdx.x;
        float4 s = __ldg(p);
#pragma unroll
        for (int c = 1; c < 8; ++c) { const float4 v = __ldg((const float4 *) ((const float *) p + c*part)); s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
        ((float4 *) (dst + t*nb1))[threadIdx.x] = s;
    }
}
static float *A, *B, *C; static int reps; static const int K = 8192, N = 1024, LDA = 288; static float * hc; static double ref[4096];
template <class F> static void go(const char * name, F f, bool check) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); f(); cudaEventRecord(a); for (int i = 0; i < reps; ++i) f(); cudaEventRecord(b);
    if (cudaGetLastError()) printf("launch error\n"); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b);
    double e = 0; if (check) { cudaMemcpy(hc, C, N*260*4, cudaMemcpyDeviceToHost); for (int t = 0; t < N; ++t) for (int r = 0; r < 4; ++r) e = std::max(e, fabs(hc[t*260 + r] - ref[t*4 + r])); }
    printf("%-28s %7.3f ms  err %.1e\n", name, ms/reps, e);
}
template <int NT, int V> static void var() {
    for (int W : {2, 4, 8}) { char n[64]; snprintf(n, 64, "tokens %d k/lane %d warps %d", NT, V, W); const int g = (N + NT*W - 1)/(NT*W);
        go(n, [&] { rest<NT, V><<<g, 32*W>>>(A, LDA, (const char *) B, K*4L, (char *) C, 260*4L, K, N); }, true); }
}
int main(int c, char ** v) {
    reps = 20; hc = (float *) malloc(N*260*4); float * ha = (float *) malloc((size_t) K*LDA*4), * hb = (float *) malloc((size_t) K*N*4);
    for (long i = 0; i < (long) K*LDA; ++i) ha[i] = (rand() % 2001 - 1000)*1e-3f; for (long i = 0; i < (long) K*N; ++i) hb[i] = (rand() % 2001 - 1000)*1e-3f;
    for (int t = 0; t < N; ++t) for (int r = 0; r < 4; ++r) { double s = 0; for (int k = 0; k < K; ++k) s += (double) ha[(long) k*LDA + r]*hb[(long) t*K + k]; ref[t*4 + r] = s; }
    for (int d = c > 1 ? atoi(v[1]) : 0, once = 1; once; once = 0) {
        cudaSetDevice(d); cudaDeviceProp p; cudaGetDeviceProperties(&p, d); printf("%s\n", p.name);
        cudaMalloc(&A, (size_t) K*LDA*4); cudaMalloc(&B, (size_t) K*N*4); cudaMalloc(&C, (size_t) 256*N*10*4); cudaMemcpy(A, ha, (size_t) K*LDA*4, cudaMemcpyHostToDevice); cudaMemcpy(B, hb, (size_t) K*N*4, cudaMemcpyHostToDevice);
        go("sum of 8 parts", [&] { sum8<<<N, 64>>>(C + 260*N, (char *) C, N, 260*4L); }, false);
        var<8, 1>(); var<4, 1>(); var<4, 4>(); var<6, 4>(); var<8, 4>(); var<2, 4>();
    }
}
