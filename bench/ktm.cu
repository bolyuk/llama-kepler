// Microbench of the top-M logits candidate kernels (patch 0054, kepler-gemv.cu): exactness against a CPU top-M and
// time per call, for a row slice of 124K logits (one card's half of the 248K vocab), 1-3 rows.
// build: nvcc -O3 -arch=sm_35 -o ktm ktm.cu ; run: CUDA_VISIBLE_DEVICES=<d> ./ktm
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>
#define GGML_CUDA_MAX_DEVICES 16
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
#define KTM_NT   256  // ktm_part
#define KTM_NC   512  // ktm_collect
#define KTM_BITS 16   // key bits the threshold is resolved to (fewer: a lower, still valid threshold)
#define KTM_CAP  512  // candidates kept per row and device; more -> overflow, llama falls back to the full row

struct ktm_request {
    const char * host  = nullptr; // row 0 of the logits llama reads now
    size_t       row   = 0;       // bytes per row in host memory
    int          nrows = 0;
    int          M     = 0;
};
static ktm_request g_ktm_req;

struct ktm_rec {
    bool         active  = false; // compact candidates of the last request read (the rows may still be on the device)
    bool         pending = false; // rows not copied yet
    const char * src     = nullptr;
    size_t       stride_t = 0;
    size_t       size    = 0;     // bytes of this device's slice of a row
    int          n       = 0;     // rows
    char       * host    = nullptr;
    size_t       stride_h = 0;
    const char * req_host = nullptr;
    cudaStream_t stream  = nullptr;
    int          M       = 0;
    float      * part    = nullptr; int part_cap = 0; // device: the thread maxima of every row
    int        * dcnt    = nullptr;                   // device: [n] candidates per row, [n] blocks done per row
    int32_t    * ids     = nullptr;                   // pinned: [n][KTM_CAP]
    float      * vals    = nullptr;
    int        * hcnt    = nullptr;                   // pinned: [n]
    int          rows_cap = 0;
};
static ktm_rec g_ktm[GGML_CUDA_MAX_DEVICES];

static __device__ __forceinline__ uint32_t ktm_key(const float f) { // order-preserving float -> uint
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// the maxima of the threads' elements of row r -> part[(r*nb + b)*KTM_NT + tid]; resets the row's counters
static __global__ void __launch_bounds__(KTM_NT) ktm_part(const char * src, const size_t stride, const int len, float * part,
        int * cnt, int * done) {
    const int r = blockIdx.y, b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
    const float * x = (const float *) (src + r*stride);
    const int c0 = (int) ((int64_t) len*b/nb), c1 = (int) ((int64_t) len*(b + 1)/nb);
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    int i = c0 + tid;
    for (; i + 3*KTM_NT < c1; i += 4*KTM_NT) {
        m0 = fmaxf(m0, __ldg(x + i));
        m1 = fmaxf(m1, __ldg(x + i + KTM_NT));
        m2 = fmaxf(m2, __ldg(x + i + 2*KTM_NT));
        m3 = fmaxf(m3, __ldg(x + i + 3*KTM_NT));
    }
    for (; i < c1; i += KTM_NT) {
        m0 = fmaxf(m0, __ldg(x + i));
    }
    part[(r*nb + b)*KTM_NT + tid] = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    if (b == 0 && tid == 0) {
        cnt[r]  = 0;
        done[r] = 0;
    }
}

// T = the M-th largest of the row's thread maxima, resolved to its top KTM_BITS key bits (bitwise radix select on the
// order-preserving keys, one barrier per bit); every element >= T goes to ids/vals (pinned, through UVA); the last
// block of the row writes the count to hcnt (pinned)
static __global__ void __launch_bounds__(KTM_NC) ktm_collect(const char * src, const size_t stride, const int len, const int M,
        const float * part, int * cnt, int * done, int32_t * ids, float * vals, int * hcnt) {
    constexpr int NV = 8; // keys per thread: nb*KTM_NT <= NV*KTM_NC
    __shared__ int ws[2][KTM_NC/32];
    const int r = blockIdx.y, b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = nb*KTM_NT;
    uint32_t k[NV];
#pragma unroll
    for (int j = 0; j < NV; ++j) {
        const int i = tid + j*KTM_NC;
        k[j] = i < n ? ktm_key(part[r*n + i]) : 0u;
    }
    uint32_t p = 0;
#pragma unroll 1
    for (int bit = 31; bit >= 32 - KTM_BITS; --bit) {
        const uint32_t c = p | (1u << bit);
        int q = 0;
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            q += k[j] >= c;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            q += __shfl_xor(q, o);
        }
        int * w = ws[bit & 1]; // alternate buffers: the next round writes the other one while slow warps still read
        if (lane == 0) {
            w[warp] = q;
        }
        __syncthreads();
        int t = lane < KTM_NC/32 ? w[lane] : 0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            t += __shfl_xor(t, o);
        }
        if (t >= M) {
            p = c;
        }
    }
    const float * x = (const float *) (src + r*stride);
    const int c0 = (int) ((int64_t) len*b/nb), c1 = (int) ((int64_t) len*(b + 1)/nb);
    for (int i0 = c0 + tid; i0 < c1; i0 += 4*KTM_NC) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { // the loads first: independent, in flight together
            const int i = i0 + j*KTM_NC;
            v[j] = i < c1 ? __ldg(x + i) : -INFINITY;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = i0 + j*KTM_NC;
            if (i < c1 && ktm_key(v[j]) >= p) {
                const int q = atomicAdd(cnt + r, 1);
                if (q < KTM_CAP) {
                    ids [r*KTM_CAP + q] = i;
                    vals[r*KTM_CAP + q] = v[j];
                }
            }
        }
    }
    __syncthreads(); // every atomicAdd of this block has returned
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(done + r, 1) == nb - 1) {
            hcnt[r] = atomicAdd(cnt + r, 0);
        }
    }
}

int main() {
    const int len = 124160, M = 64;
    int nsm; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 2.5f);
    float * d; CK(cudaMalloc(&d, 3*(size_t)len*4));
    float * part; CK(cudaMalloc(&part, 3*nsm*KTM_NT*4));
    int * cnt; CK(cudaMalloc(&cnt, 6*4)); int * done = cnt + 3;
    int32_t * ids; float * vals; int * hc;
    CK(cudaMallocHost(&ids, 3*KTM_CAP*4)); CK(cudaMallocHost(&vals, 3*KTM_CAP*4)); CK(cudaMallocHost(&hc, 3*4));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    int bad = 0, maxc = 0, minc = 1 << 30;
    for (int trial = 0; trial < 200; ++trial) {
        const int R = 1 + trial % 3;
        std::vector<float> h(3*(size_t)len);
        for (auto & v : h) v = nd(rng);
        // a peaked head like real logits: a few hundred tokens well above the bulk, sometimes clustered in one region
        for (int r = 0; r < R; ++r) {
            const int base = trial % 4 == 0 ? (int)(rng() % (len - 2000)) : -1;
            for (int j = 0; j < 300; ++j) {
                const int i = base >= 0 ? base + (int)(rng() % 2000) : (int)(rng() % len);
                h[(size_t)r*len + i] = 8.f + 12.f*std::pow((float)(rng() % 10000)/10000.f, 2.f);
            }
        }
        CK(cudaMemcpy(d, h.data(), (size_t)R*len*4, cudaMemcpyHostToDevice));
        
        ktm_part<<<dim3(nsm, R), KTM_NT, 0, st>>>((const char *)d, (size_t)len*4, len, part, cnt, done);
        ktm_collect<<<dim3(nsm, R), KTM_NC, 0, st>>>((const char *)d, (size_t)len*4, len, M, part, cnt, done, ids, vals, hc);
        
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < R; ++r) {
            std::vector<float> row(h.begin() + (size_t)r*len, h.begin() + (size_t)(r+1)*len);
            std::vector<float> srt = row; std::nth_element(srt.begin(), srt.begin() + M - 1, srt.end(), std::greater<float>());
            const float vM = srt[M - 1];
            int c = hc[r]; maxc = std::max(maxc, c); minc = std::min(minc, c);
            if (c > KTM_CAP) { bad++; continue; }
            int have = 0;
            for (int i = 0; i < c; ++i) { if (row[ids[r*KTM_CAP + i]] != vals[r*KTM_CAP + i]) bad++; if (vals[r*KTM_CAP + i] >= vM) have++; }
            int need = 0; for (float v : row) need += v >= vM;
            if (have != need) bad++;
        }
    }
    printf("exactness: %d bad, candidates per row min %d max %d (M=%d)\n", bad, minc, maxc, M);
    for (int mode = 1; mode < 3; ++mode) {
        const int R = 2;
        for (int it = 0; it < 20; ++it) {
            if (it == 10) CK(cudaEventRecord(e0, st));
            if (mode == 1) ktm_part<<<dim3(nsm, R), KTM_NT, 0, st>>>((const char *)d, (size_t)len*4, len, part, cnt, done);
            if (mode == 2) ktm_collect<<<dim3(nsm, R), KTM_NC, 0, st>>>((const char *)d, (size_t)len*4, len, M, part, cnt, done, ids, vals, hc);
        }
        CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        printf("R=2 part %d: %.1f us\n", mode, ms*1000/10);
    }
    for (int R = 1; R <= 3; ++R) {
        for (int it = 0; it < 20; ++it) {
            if (it == 10) CK(cudaEventRecord(e0, st));
            
            ktm_part<<<dim3(nsm, R), KTM_NT, 0, st>>>((const char *)d, (size_t)len*4, len, part, cnt, done);
            ktm_collect<<<dim3(nsm, R), KTM_NC, 0, st>>>((const char *)d, (size_t)len*4, len, M, part, cnt, done, ids, vals, hc);
            
        }
        CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        printf("R=%d: %.1f us per call (2 kernels)\n", R, ms*1000/10);
    }
    return 0;
}
