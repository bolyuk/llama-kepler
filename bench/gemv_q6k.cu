// Kepler Q6_K GEMV prototype: y[N] = W[N,K] (q6_K) * x[K] (f32)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define QK_K 256
struct block_q6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
static_assert(sizeof(block_q6_K) == 210, "size");
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)
static float h2f(uint16_t h) { __half x; memcpy(&x, &h, 2); return __half2float(x); }
static uint16_t f2h(float f) { __half x = __float2half(f); uint16_t h; memcpy(&h, &x, 2); return h; }

static void ref_gemv(const block_q6_K * W, const float * x, double * y, int N, int K) {
    const int nb = K / QK_K;
    for (int r = 0; r < N; ++r) {
        double acc = 0;
        for (int ib = 0; ib < nb; ++ib) {
            const block_q6_K & b = W[(size_t) r*nb + ib];
            const double d = h2f(b.d);
            const float * xb = x + ib*QK_K;
            for (int n = 0; n < 2; ++n) {
                const uint8_t * ql = b.ql + 64*n; const uint8_t * qh = b.qh + 32*n; const int8_t * sc = b.scales + 8*n;
                for (int l = 0; l < 32; ++l) {
                    const int is = l/16;
                    const int q1 = (int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                    acc += d*sc[is+0]*q1*xb[128*n + l +  0];
                    acc += d*sc[is+2]*q2*xb[128*n + l + 32];
                    acc += d*sc[is+4]*q3*xb[128*n + l + 64];
                    acc += d*sc[is+6]*q4*xb[128*n + l + 96];
                }
            }
        }
        y[r] = acc;
    }
}

#define B2F(t, k) __int_as_float(__byte_perm((t), 0x3F000000u, 0x7044u | ((k) << 8)))  // 0.5 + byte/256

// aligned 32-bit word at p (p is 4-aligned if M2 == false, 2-aligned otherwise)
template <bool M2>
static __device__ __forceinline__ uint32_t ldw(const char * p) {
    if (!M2) {
        return __ldg((const uint32_t *) p);
    }
    const uint32_t * a = (const uint32_t *) (p - 2);
    return __byte_perm(__ldg(a), __ldg(a + 1), 0x5432);
}

// lanes 0..15: block ib, lanes 16..31: block ib+2 (same parity -> same alignment for the whole warp)
// within 16 lanes: n = half (128 weights), l = 4*(lane&7): 16 weights per lane
template <int R, bool M2>
static __device__ __forceinline__ void q6_step(const char * __restrict__ W, const float * __restrict__ x, float * acc,
        const int row0, const int nrows, const int64_t row_stride, const int ib, const int n, const int l) {
    const float4 * xp = (const float4 *) (x + ib*QK_K + 128*n + l);
    const float4 x0 = __ldg(xp), x1 = __ldg(xp + 8), x2 = __ldg(xp + 16), x3 = __ldg(xp + 24);
    const float s0 = (x0.x + x0.y) + (x0.z + x0.w), s1 = (x1.x + x1.y) + (x1.z + x1.w);
    const float s2 = (x2.x + x2.y) + (x2.z + x2.w), s3 = (x3.x + x3.y) + (x3.z + x3.w);
    const int is = l >> 4;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, nrows - 1);
        const char * b = W + row*row_stride + (int64_t) ib*210;
        const uint32_t qlo = ldw<M2>(b + 64*n + l);
        const uint32_t qhi = ldw<M2>(b + 64*n + 32 + l);
        const uint32_t qh  = ldw<M2>(b + 128 + 32*n + l);
        const float d = __half2float(__ushort_as_half(__ldg((const unsigned short *) (b + 208))));
        const uint32_t v1 = (qlo & 0x0F0F0F0Fu)        | ((qh << 4) & 0x30303030u);
        const uint32_t v2 = (qhi & 0x0F0F0F0Fu)        | ((qh << 2) & 0x30303030u);
        const uint32_t v3 = ((qlo >> 4) & 0x0F0F0F0Fu) | ( qh       & 0x30303030u);
        const uint32_t v4 = ((qhi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
        float a1 = B2F(v1,0)*x0.x; a1 = fmaf(B2F(v1,1), x0.y, a1); a1 = fmaf(B2F(v1,2), x0.z, a1); a1 = fmaf(B2F(v1,3), x0.w, a1);
        float a2 = B2F(v2,0)*x1.x; a2 = fmaf(B2F(v2,1), x1.y, a2); a2 = fmaf(B2F(v2,2), x1.z, a2); a2 = fmaf(B2F(v2,3), x1.w, a2);
        float a3 = B2F(v3,0)*x2.x; a3 = fmaf(B2F(v3,1), x2.y, a3); a3 = fmaf(B2F(v3,2), x2.z, a3); a3 = fmaf(B2F(v3,3), x2.w, a3);
        float a4 = B2F(v4,0)*x3.x; a4 = fmaf(B2F(v4,1), x3.y, a4); a4 = fmaf(B2F(v4,2), x3.z, a4); a4 = fmaf(B2F(v4,3), x3.w, a4);
        // scales sc[8n + is + {0,2,4,6}]: bytes is, is+2 of word 8n+0..3 and is, is+2 of word 8n+4..7 (is in {0,1})
        const uint32_t sa = ldw<M2>(b + 192 + 8*n), sb = ldw<M2>(b + 192 + 8*n + 4);
        const float c1 = (float) (int8_t) (sa >> (8*is)),       c2 = (float) (int8_t) (sa >> (8*(is+2)));
        const float c3 = (float) (int8_t) (sb >> (8*is)),       c4 = (float) (int8_t) (sb >> (8*(is+2)));
        // sum (v-32) x = 256*(sum f x) - 160*sum x   with f = 0.5 + v/256
        acc[r] = fmaf(d, c1*fmaf(256.f, a1, -160.f*s0) + c2*fmaf(256.f, a2, -160.f*s1)
                       + c3*fmaf(256.f, a3, -160.f*s2) + c4*fmaf(256.f, a4, -160.f*s3), acc[r]);
    }
}

template <int R, int NW, int MINB>
__global__ void __launch_bounds__(NW*32, MINB) gemv_q6k_kepler(const char * __restrict__ W, const float * __restrict__ x,
        float * __restrict__ y, const int nrows, const int nb, const int64_t row_stride) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x*NW + threadIdx.x/32) * R;
    if (row0 >= nrows) return;
    const int half16 = lane >> 4, n = (lane >> 3) & 1, l = 4*(lane & 7);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    // steps over block pairs {4k, 4k+2} (even, 4-aligned) and {4k+1, 4k+3} (odd, 2-aligned); nb % 4 == 0 assumed here
    for (int base = 0; base < nb; base += 4) {
        q6_step<R, false>(W, x, acc, row0, nrows, row_stride, base + 2*half16,     n, l);
        q6_step<R, true >(W, x, acc, row0, nrows, row_stride, base + 2*half16 + 1, n, l);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0 && row0 + r < nrows) y[row0 + r] = v;
    }
}

template <int R, int NW, int MINB>
static float run(const char * W, const float * x, float * y, int N, int nb, int iters) {
    const int grid = ((N + R - 1)/R + NW - 1) / NW;
    gemv_q6k_kepler<R, NW, MINB><<<grid, NW*32>>>(W, x, y, N, nb, (int64_t) nb*210);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) gemv_q6k_kepler<R, NW, MINB><<<grid, NW*32>>>(W, x, y, N, nb, (int64_t) nb*210);
    cudaEventRecord(b); CK(cudaEventSynchronize(b));
    float ms; cudaEventElapsedTime(&ms, a, b); return ms*1000.f/iters;
}

int main() {
    const int shapes[][2] = { {4096, 4096}, {4096, 12288}, {12288, 4096}, {4096, 248320}, {2048, 248320}, {1024, 2048} };
    srand(2);
    for (auto & sh : shapes) {
        const int K = sh[0], N = sh[1], nb = K / QK_K;
        std::vector<block_q6_K> hW((size_t) N*nb);
        for (auto & b : hW) {
            for (auto & c : b.ql) c = rand() & 0xFF;
            for (auto & c : b.qh) c = rand() & 0xFF;
            for (auto & c : b.scales) c = (int8_t) ((rand() % 255) - 127);
            b.d = f2h(0.0005f + 0.001f*(rand()/(float)RAND_MAX));
        }
        std::vector<float> hx(K); for (auto & v : hx) v = 2.f*(rand()/(float)RAND_MAX) - 1.f;
        char * dW; float * dx, * dy;
        const size_t bytes = hW.size()*sizeof(block_q6_K);
        CK(cudaMalloc(&dW, bytes)); CK(cudaMalloc(&dx, K*4)); CK(cudaMalloc(&dy, N*4));
        CK(cudaMemcpy(dW, hW.data(), bytes, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, hx.data(), K*4, cudaMemcpyHostToDevice));
        const int nref = N < 2048 ? N : 2048;
        std::vector<double> yr(nref); ref_gemv(hW.data(), hx.data(), yr.data(), nref, K);
        const int iters = bytes > 1e8 ? 20 : 200;
        auto report = [&](const char * name, float us) {
            std::vector<float> hy(N); CK(cudaMemcpy(hy.data(), dy, N*4, cudaMemcpyDeviceToHost));
            double err = 0, mag = 0; for (int i = 0; i < nref; ++i) { err = fmax(err, fabs(hy[i]-yr[i])); mag = fmax(mag, fabs(yr[i])); }
            printf("K=%5d N=%6d %-10s %8.1f us %6.1f GB/s  rel %.2e\n", K, N, name, us, bytes/us/1e3, err/mag);
            CK(cudaMemset(dy, 0, N*4));
        };
        report("R2NW8m2", run<2,8,2>(dW, dx, dy, N, nb, iters));
        report("R4NW8m2", run<4,8,2>(dW, dx, dy, N, nb, iters));
        report("R4NW4m4", run<4,4,4>(dW, dx, dy, N, nb, iters));
        report("R8NW4m2", run<8,4,2>(dW, dx, dy, N, nb, iters));
        cudaFree(dW); cudaFree(dx); cudaFree(dy);
    }
}
