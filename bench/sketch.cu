// 1-bit sketch lm_head for the MTP draft (Kepler). usage: sketch lmhead.q6k lmx.f32 [row0 nrows]
// sketch: per row r the sign bits of c = w_r - mu and s_r = mean|c|; score_r = s_r * (2 * sum_{bit=1} x - sum x).
// candidates: per-thread top-2 -> per-block top-16; exact q6_K rescore of the candidates, -inf elsewhere.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define QK_K 256
struct block_q6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

// element l (0..255) of a q6_K block
static __device__ __forceinline__ float kgs_q6_elem(const block_q6_K * b, const int l) {
    const int n = l >> 7, j = l & 127, q = j >> 5, l2 = j & 31;
    const uint8_t qlb = b->ql[n*64 + l2 + ((q & 1) << 5)];
    const int lo = (q & 2) ? (qlb >> 4) : (qlb & 0xF);
    const int hi = (b->qh[n*32 + l2] >> (2*q)) & 3;
    const float d = __half2float(*(const half *) &b->d);
    return d * b->scales[n*8 + (l2 >> 4) + 2*q] * (float) ((lo | (hi << 4)) - 32);
}

// partial column sums: block b covers rows [b*N/G, (b+1)*N/G), thread t columns t + 256*i
static __global__ void kgs_mu_partial(const block_q6_K * W, const int nrows, const int nb, float * part) {
    const int r0 = (int) ((int64_t) nrows * blockIdx.x / gridDim.x), r1 = (int) ((int64_t) nrows * (blockIdx.x + 1) / gridDim.x);
    float acc[8] = {};
    for (int r = r0; r < r1; ++r) {
        for (int i = 0; i < nb; ++i) acc[i] += kgs_q6_elem(W + (int64_t) r*nb + i, threadIdx.x);
    }
    for (int i = 0; i < nb; ++i) part[(int64_t) blockIdx.x*nb*256 + i*256 + threadIdx.x] = acc[i];
}
static __global__ void kgs_mu_final(const float * part, const int nparts, const int K, const int nrows, float * mu) {
    for (int k = blockIdx.x*blockDim.x + threadIdx.x; k < K; k += gridDim.x*blockDim.x) {
        double s = 0; for (int p = 0; p < nparts; ++p) s += part[(int64_t) p*K + k];
        mu[k] = (float) (s / nrows);
    }
}
// one warp per row: word w = ballot over columns 32w + lane. bits layout: [w/4][row][4] (uint4 per row per 4 words)
static __global__ void kgs_build_bits(const block_q6_K * W, const int nrows, const int nb, const float * mu, uint32_t * bits, float * scale) {
    const int r = blockIdx.x * (blockDim.x/32) + threadIdx.x/32, lane = threadIdx.x & 31;
    if (r >= nrows) return;
    const int nw = nb * 8; // words per row
    float sa = 0.f;
    for (int w = 0; w < nw; ++w) {
        const int k = 32*w + lane;
        const float c = kgs_q6_elem(W + (int64_t) r*nb + k/256, k & 255) - mu[k];
        sa += fabsf(c);
        const uint32_t m = __ballot_sync(0xffffffffu, c >= 0.f);
        if (lane == 0) bits[((int64_t) (w >> 2) * nrows + r)*4 + (w & 3)] = m;
    }
    for (int o = 16; o > 0; o >>= 1) sa += __shfl_xor_sync(0xffffffffu, sa, o);
    if (lane == 0) scale[r] = sa / (32.f * nw);
}

#define KGS_T 16
// score + candidate selection. grid = G blocks of 256, smem: nibble table (K/4*16 floats) + 512 candidates
template <int NT>
static __global__ void __launch_bounds__(NT) kgs_score(const uint4 * bits, const float * scale, const int nrows, const int K,
        const float * x, int * cand, float * y) {
    extern __shared__ float kgs_sm[];
    float * T = kgs_sm;                    // [K/4][16]
    float * cs = kgs_sm + K*4;             // NT candidate scores
    int   * ci = (int *) (cs + NT);        // NT candidate rows
    __shared__ float red[NT/32];
    const int tid = threadIdx.x;
    // table: T[p*16 + v] = sum_{j<4, v>>j & 1} x[4p + j]
    for (int e = tid; e < K*4; e += NT) {
        const int p = e >> 4, v = e & 15;
        const float4 xv = *(const float4 *) (x + 4*p);
        T[e] = ((v & 1) ? xv.x : 0.f) + ((v & 2) ? xv.y : 0.f) + ((v & 4) ? xv.z : 0.f) + ((v & 8) ? xv.w : 0.f);
    }
    float sx = 0.f;
    for (int k = tid; k < K; k += NT) sx += x[k];
    for (int o = 16; o > 0; o >>= 1) sx += __shfl_xor_sync(0xffffffffu, sx, o);
    if ((tid & 31) == 0) red[tid >> 5] = sx;
    __syncthreads();
    sx = 0.f;
    for (int i = 0; i < NT/32; ++i) sx += red[i];
    const int r0 = (int) ((int64_t) nrows * blockIdx.x / gridDim.x), r1 = (int) ((int64_t) nrows * (blockIdx.x + 1) / gridDim.x);
    const int nq = K / 128; // uint4 per row
    float b0 = -INFINITY; int i0 = -1;
    for (int r = r0 + tid; r < r1; r += NT) {
        float p = 0.f;
#pragma unroll 4
        for (int q = 0; q < nq; ++q) {
            const uint4 u = __ldg(bits + (int64_t) q*nrows + r);
            const float * Tq = T + q*512; // 32 nibbles per uint4 -> 32*16 floats
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
#pragma unroll
                for (int n = 0; n < 8; ++n) p += Tq[(h*8 + n)*16 + ((w[h] >> (4*n)) & 15)];
            }
        }
        const float s = __ldg(scale + r) * (2.f*p - sx);
        if (s > b0) { b0 = s; i0 = r; }
        y[r] = -INFINITY;
    }
    cs[tid] = b0; ci[tid] = i0;
    __syncthreads();
    // bitonic sort of NT (descending)
    for (int k = 2; k <= NT; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < NT; i += NT) {
                const int l = i ^ j;
                if (l > i) {
                    const bool desc = (i & k) == 0;
                    if ((cs[i] < cs[l]) == desc) { float t = cs[i]; cs[i] = cs[l]; cs[l] = t; int u = ci[i]; ci[i] = ci[l]; ci[l] = u; }
                }
            }
            __syncthreads();
        }
    }
    if (tid < KGS_T) cand[blockIdx.x*KGS_T + tid] = ci[tid];
}
// exact q6_K dot for each candidate: one warp per candidate
static __global__ void __launch_bounds__(256) kgs_rescore(const block_q6_K * W, const int nb, const float * x, const int * cand, float * y) {
    __shared__ float red[8];
    const int r = cand[blockIdx.x];
    if (r < 0) return;
    float acc = 0.f;
    for (int i = 0; i < nb; ++i) acc += kgs_q6_elem(W + (int64_t) r*nb + i, threadIdx.x) * x[i*256 + threadIdx.x];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) y[r] = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
}
// reference exact GEMV (one warp per row)
static __global__ void ref_gemv(const block_q6_K * W, const int nrows, const int nb, const float * x, float * y) {
    const int r = blockIdx.x * (blockDim.x/32) + threadIdx.x/32, lane = threadIdx.x & 31;
    if (r >= nrows) return;
    float acc = 0.f;
    for (int k = lane; k < nb*256; k += 32) acc += kgs_q6_elem(W + (int64_t) r*nb + k/256, k & 255) * x[k];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[r] = acc;
}

int main(int argc, char ** argv) {
    const int K = 2048, nb = K / QK_K;
    FILE * f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); const long N_all = ftell(f) / (nb * (long) sizeof(block_q6_K));
    const int row0 = argc > 4 ? atoi(argv[3]) : 0, N = argc > 4 ? atoi(argv[4]) : (int) (N_all / 2);
    std::vector<block_q6_K> hW((size_t) N*nb); fseek(f, (long) row0*nb*sizeof(block_q6_K), SEEK_SET);
    if (fread(hW.data(), sizeof(block_q6_K), hW.size(), f) != hW.size()) return 1; fclose(f);
    FILE * fx = fopen(argv[2], "rb"); fseek(fx, 0, SEEK_END); const int NX = ftell(fx) / (K*4); fseek(fx, 0, SEEK_SET);
    std::vector<float> hX((size_t) NX*K); if (fread(hX.data(), 4, hX.size(), fx) != hX.size()) return 1; fclose(fx);
    printf("rows %d..%d (%d), %d x vectors\n", row0, row0 + N, N, NX);
    block_q6_K * dW; float *dX, *dy, *dyr, *dmu, *dpart, *dscale; uint32_t * dbits; int * dcand;
    CK(cudaMalloc(&dW, hW.size()*sizeof(block_q6_K))); CK(cudaMemcpy(dW, hW.data(), hW.size()*sizeof(block_q6_K), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dX, hX.size()*4)); CK(cudaMemcpy(dX, hX.data(), hX.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dy, N*4)); CK(cudaMalloc(&dyr, N*4)); CK(cudaMalloc(&dmu, K*4)); CK(cudaMalloc(&dscale, N*4));
    const int NP = 240; CK(cudaMalloc(&dpart, (size_t) NP*K*4)); CK(cudaMalloc(&dbits, (size_t) N*K/8));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); float ms;
    CK(cudaEventRecord(e0));
    kgs_mu_partial<<<NP, 256>>>(dW, N, nb, dpart); kgs_mu_final<<<8, 256>>>(dpart, NP, K, N, dmu);
    kgs_build_bits<<<(N + 7)/8, 256>>>(dW, N, nb, dmu, dbits, dscale);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms, e0, e1));
    printf("build %.1f ms\n", ms);
    int dev; CK(cudaGetDevice(&dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev));
    auto runv = [&](auto kern, int NT, int G) {
        const int smem = K*4*4 + NT*8;
        CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        CK(cudaMalloc(&dcand, G*KGS_T*4));
        int agree = 0; float t_score = 0, t_res = 0;
        for (int j = 0; j < NX; ++j) {
            const float * x = dX + (size_t) j*K;
            CK(cudaEventRecord(e0)); kern<<<G, NT, smem>>>((const uint4 *) dbits, dscale, N, K, x, dcand, dy);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms, e0, e1)); t_score += ms;
            CK(cudaEventRecord(e0)); kgs_rescore<<<G*KGS_T, 256>>>(dW, nb, x, dcand, dy);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms, e0, e1)); t_res += ms;
            ref_gemv<<<(N + 7)/8, 256>>>(dW, N, nb, x, dyr);
            std::vector<float> a(N), b(N); CK(cudaMemcpy(a.data(), dy, N*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), dyr, N*4, cudaMemcpyDeviceToHost));
            const int ia = std::max_element(a.begin(), a.end()) - a.begin(), ib = std::max_element(b.begin(), b.end()) - b.begin();
            agree += ia == ib;
        }
        printf("NT=%4d G=%3d: argmax agree %d/%d, score %.1f us, rescore %.1f us\n", NT, G, agree, NX, 1000*t_score/NX, 1000*t_res/NX);
        CK(cudaFree(dcand));
    };
    runv(kgs_score<1024>, 1024, 15);
    runv(kgs_score<1024>, 1024, 30);
    runv(kgs_score<512>, 512, 15);
    runv(kgs_score<512>, 512, 30);
    runv(kgs_score<512>, 512, 60);
}
