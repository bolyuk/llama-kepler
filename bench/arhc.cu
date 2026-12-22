// Fused AllReduce + hc_post + rms_norm with cold instruction caches, one card talking to itself (its own flags and rows come back
// through host memory = the late card of a pair). Variants: helper blocks that run the code behind the exchange early (writes off)
// so that L2 holds it, and a not unrolled warp sum.
#include "cold.cuh"
#include "dsv4-hc.cu"
template <int BS, int HC, int V4, int UW>
static __global__ void __launch_bounds__(BS, 2) arhc(
        float * x, const bool write_x, const bool barrier, const float * residual, const float * post, const float * gamma,
        float * dst, float * xn, const int n_embd,
        const int64_t sr1, const int64_t sr2, const int64_t sp0, const int64_t sp1,
        const int64_t sd1, const int64_t sd2, const int64_t sn1, const int64_t sn2, const int64_t sg1,
        const float gate_in, const float gate_out, const float eps, const ggml_cuda_ar_dev_args a, const int n_ar) {
    const bool helper = blockIdx.x >= n_ar;
    const int t = helper ? (blockIdx.x - n_ar) % n_ar : blockIdx.x, tid = threadIdx.x;
    float4 * xr = (float4 *) (x + (int64_t) t*n_embd);
    float4 xs[V4];
    int token = 0;
    if (!helper) {
        token = kg_ar_dt_token(a);
        const int slot  = token & 1;
        float       * hm = a.host_mine  + (size_t) slot*KG_AR_DT_MAX_ELEMS;
        const float * ho = a.host_other + (size_t) slot*KG_AR_DT_MAX_ELEMS;
        const int base4  = t * (n_embd / 4);
#pragma unroll
        for (int k = 0; k < V4; ++k) { xs[k] = xr[tid + k*BS]; kg_ar_stage4<0>(hm, base4 + tid + k*BS, xs[k]); }
        __threadfence_system();
        __syncthreads();
        if (tid < KG_AR_DT_FLAGS) {
            if (tid % n_ar == blockIdx.x) *(volatile int *) (a.arr_mine + slot*KG_AR_DT_SLOT_INTS + tid*KG_AR_DT_FLAG_INTS) = token;
            __threadfence_system();
            const volatile int * f = (const volatile int *) (a.arr_other + slot*KG_AR_DT_SLOT_INTS + tid*KG_AR_DT_FLAG_INTS);
            while (*f != token) { }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < V4; ++k) {
            const float4 o = kg_ar_recv4<0>(ho, base4 + tid + k*BS);
            xs[k] = make_float4(xs[k].x + o.x, xs[k].y + o.y, xs[k].z + o.z, xs[k].w + o.w);
        }
    } else {
#pragma unroll
        for (int k = 0; k < V4; ++k) xs[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float p[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) p[s] = gate_out * (1.0f / (1.0f + expf(-(gate_in * post[s*sp0 + t*sp1]))));
    float4 v[HC][V4]; float ss[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) ss[s] = 0.0f;
#pragma unroll
    for (int k = 0; k < V4; ++k) {
        const int i4 = tid + k*BS; const float4 xv = xs[k];
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float4 r = ((const float4 *) (residual + s*sr1 + t*sr2))[i4];
            float4 o;
            o.x = fmaf(xv.x, p[s], r.x); o.y = fmaf(xv.y, p[s], r.y); o.z = fmaf(xv.z, p[s], r.z); o.w = fmaf(xv.w, p[s], r.w);
            v[s][k] = o;
            ss[s] = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, fmaf(o.w, o.w, ss[s]))));
        }
    }
    __shared__ float4 red[BS/32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int s = 0; s < HC; ++s) ss[s] += __shfl_xor_sync(0xffffffff, ss[s], o);
    }
    if ((tid & 31) == 0) red[tid/32] = make_float4(ss[0], ss[1], ss[2], ss[3]);
    __syncthreads();
    if (barrier && !helper) {
        if (tid == 0) { __threadfence(); atomicAdd(a.ctr + 2, 1); while (*(const volatile int *) (a.ctr + 2) < n_ar) { } }
        __syncthreads();
    }
    if (write_x && !helper) {
#pragma unroll
        for (int k = 0; k < V4; ++k) xr[tid + k*BS] = xs[k];
    }
    float sum[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) sum[s] = 0.0f;
#pragma unroll UW
    for (int w = 0; w < BS/32; ++w) { const float4 r = red[w]; sum[0] += r.x; sum[1] += r.y; sum[2] += r.z; sum[3] += r.w; }
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const float scale = rsqrtf(sum[s] / n_embd + eps);
#pragma unroll
        for (int k = 0; k < V4; ++k) {
            const int i4 = tid + k*BS;
            const float4 g = ((const float4 *) (gamma + s*sg1))[i4]; const float4 o = v[s][k];
            const float4 q = make_float4(o.x*scale*g.x, o.y*scale*g.y, o.z*scale*g.z, o.w*scale*g.w);
            if (!helper) { ((float4 *) (dst + s*sd1 + t*sd2))[i4] = o; ((float4 *) (xn + s*sn1 + t*sn2))[i4] = q; }
            else if (q.x == 12345.678f) ((float4 *) xn)[0] = q; // keeps the loads
        }
    }
    if (!helper) {
        __syncthreads();
        if (tid == 0) { __threadfence(); if (atomicAdd(a.ctr + 1, 1) == n_ar - 1) { a.ctr[1] = 0; a.ctr[2] = 0; a.ctr[0] = token; __threadfence(); } }
    }
}
static float * B, * D; static ggml_cuda_ar_dev_args A;
template <typename F> static void rep(const char * n, F f) {
    const double w = cold_tm(f, 100), c = cold_time(f); std::vector<float> h(4*2048*4*2); CK(cudaMemcpy(h.data(), D, h.size()*4, cudaMemcpyDeviceToHost));
    unsigned long long m = 1469598103934665603ull; for (float v : h) { m ^= *(unsigned *) &v; m *= 1099511628211ull; }
    printf("  %-40s warm %6.2f  cold %6.2f us  out %016llx\n", n, w, c, m); fflush(stdout); CK(cudaMemset(D, 0, 1 << 20)); }
int main() {
    srand(1); cold_init(); std::vector<float> x(1 << 18); for (auto & v : x) v = (rand()/(float) RAND_MAX*2 - 1)*0.1f;
    CK(cudaMalloc(&B, x.size()*4)); CK(cudaMemcpy(B, x.data(), x.size()*4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&D, 1 << 20));
    CK(cudaMalloc(&A.ctr, 4096)); CK(cudaMemset(A.ctr, 0, 4096)); float * hm; int * hf;
    CK(cudaHostAlloc(&hm, 2*KG_AR_DT_MAX_ELEMS*4, cudaHostAllocMapped)); CK(cudaHostAlloc(&hf, 4096, cudaHostAllocMapped)); memset(hf, 0, 4096);
    A.host_mine = hm; A.host_other = hm; A.arr_mine = hf; A.arr_other = hf;
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("%s\n", p.name);
#define ARGS(nt) (B + 200000, false, false, B, B + 210000, B + 220000, D, D + 4*2048*4, 2048, (int64_t) 2048, (int64_t) 8192, (int64_t) 1, (int64_t) 4, (int64_t) 2048, (int64_t) 8192, (int64_t) 2048, (int64_t) 8192, (int64_t) 2048, 1.0f, 2.0f, 1e-6f, A
    for (int nt = 1; nt <= 3; ++nt) {
        printf("%d tokens\n", nt);
        rep("old", [&](int) { kg_ar_hc_post_rms_norm_f32<512, 4, 1, 0><<<nt, 512>>>ARGS(nt)); });
        rep("sum unrolled, no helper", [&](int) { arhc<512, 4, 1, 16><<<nt, 512>>>ARGS(nt), nt); });
        rep("sum unrolled, 1 helper", [&](int) { arhc<512, 4, 1, 16><<<nt + 1, 512>>>ARGS(nt), nt); });
        rep("sum loop, no helper", [&](int) { arhc<512, 4, 1, 1><<<nt, 512>>>ARGS(nt), nt); });
        rep("sum loop, 1 helper", [&](int) { arhc<512, 4, 1, 1><<<nt + 1, 512>>>ARGS(nt), nt); });
        rep("sum loop, helper per token", [&](int) { arhc<512, 4, 1, 1><<<2*nt, 512>>>ARGS(nt), nt); });
    }
}
