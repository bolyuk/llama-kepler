// Kepler-oriented Q4_K GEMV prototype: y[N] = W[N,K] (q4_K) * x[K] (f32)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define QK_K 256
struct block_q4_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
static_assert(sizeof(block_q4_K) == 144, "size");

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

// ---------- CPU reference ----------
static void get_sm_host(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4); m = (q[j+4] >> 4) | ((q[j] >> 6) << 4); }
}
static float h2f(uint16_t h) { __half x; memcpy(&x, &h, 2); return __half2float(x); }
static uint16_t f2h(float f) { __half x = __float2half(f); uint16_t h; memcpy(&h, &x, 2); return h; }

static void ref_gemv(const block_q4_K * W, const float * x, double * y, int N, int K) {
    const int nb = K / QK_K;
    for (int r = 0; r < N; ++r) {
        double acc = 0;
        for (int ib = 0; ib < nb; ++ib) {
            const block_q4_K & b = W[(size_t) r*nb + ib];
            const double d = h2f(b.d), dmin = h2f(b.dmin);
            for (int j = 0; j < 4; ++j) {
                int sc0, m0, sc1, m1; get_sm_host(2*j, b.scales, sc0, m0); get_sm_host(2*j+1, b.scales, sc1, m1);
                for (int l = 0; l < 32; ++l) {
                    const int q = b.qs[32*j + l];
                    acc += (d*sc0*(q & 0xF) - dmin*m0) * x[ib*256 + 64*j + l];
                    acc += (d*sc1*(q >> 4)  - dmin*m1) * x[ib*256 + 64*j + 32 + l];
                }
            }
        }
        y[r] = acc;
    }
}

// ---------- GPU ----------
static __device__ __forceinline__ uint32_t sbyte(uint32_t s0, uint32_t s1, uint32_t s2, int i) {
    const uint32_t w = i < 4 ? s0 : (i < 8 ? s1 : s2);
    return (w >> (8*(i & 3))) & 0xFF;
}
// 6-bit scale/min of sub-block j (0..7) from the 12 packed bytes held in s0,s1,s2
static __device__ __forceinline__ void get_sm(int j, uint32_t s0, uint32_t s1, uint32_t s2, float & sc, float & mn) {
    int d, m;
    if (j < 4) { d = sbyte(s0,s1,s2,j) & 63; m = sbyte(s0,s1,s2,j+4) & 63; }
    else { d = (sbyte(s0,s1,s2,j+4) & 0xF) | ((sbyte(s0,s1,s2,j-4) >> 6) << 4);
           m = (sbyte(s0,s1,s2,j+4) >> 4) | ((sbyte(s0,s1,s2,j) >> 6) << 4); }
    sc = (float) d; mn = (float) m;
}

// float(0.5 + v/256) from nibble-byte k of t (t bytes are 0..15)
#define NIB2F(t, k) __int_as_float(__byte_perm((t), 0x3F000000u, 0x7044u | ((k) << 8)))

// lane layout: 8 lanes per q4_K block (16 B of qs each), 4 blocks per warp iteration, R rows per warp
template <int R, int NW>
__global__ void __launch_bounds__(NW*32) gemv_q4k_kepler(const block_q4_K * __restrict__ W, const float * __restrict__ x,
                                                       float * __restrict__ y, const int N, const int nb) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x*NW + threadIdx.x/32) * R;
    if (row0 >= N) return;
    const int sub = lane >> 3;     // block within iteration
    const int s   = lane & 7;      // 16-byte segment of qs
    const int j   = s >> 1;        // 64-weight chunk
    const int l0  = (s & 1) * 16;  // offset within the 32 lo / 32 hi weights of chunk j

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int ib = sub; ib < nb; ib += 4) {
        const float4 * xl = (const float4 *) (x + ib*QK_K + 64*j + l0);
        float4 xv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) { xv[i] = __ldg(xl + i); xv[4+i] = __ldg(xl + 8 + i); }
        float sxl = 0.f, sxh = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { sxl += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w); sxh += (xv[4+i].x + xv[4+i].y) + (xv[4+i].z + xv[4+i].w); }

        uint4 q[R]; uint32_t dm[R], s0[R], s1[R], s2[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, N - 1);
            const block_q4_K * b = W + (size_t) row*nb + ib;
            q[r]  = __ldg((const uint4 *) b->qs + s);
            dm[r] = __ldg((const uint32_t *) b);
            s0[r] = __ldg((const uint32_t *) b + 1);
            s1[r] = __ldg((const uint32_t *) b + 2);
            s2[r] = __ldg((const uint32_t *) b + 3);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t qq[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
            float al = 0.f, ah = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t tl = qq[w] & 0x0F0F0F0Fu;
                const uint32_t th = (qq[w] >> 4) & 0x0F0F0F0Fu;
                const float4 a = xv[w], c = xv[4+w];
                al = fmaf(NIB2F(tl,0), a.x, al); al = fmaf(NIB2F(tl,1), a.y, al); al = fmaf(NIB2F(tl,2), a.z, al); al = fmaf(NIB2F(tl,3), a.w, al);
                ah = fmaf(NIB2F(th,0), c.x, ah); ah = fmaf(NIB2F(th,1), c.y, ah); ah = fmaf(NIB2F(th,2), c.z, ah); ah = fmaf(NIB2F(th,3), c.w, ah);
            }
            const float d    = __half2float(__ushort_as_half((unsigned short) (dm[r] & 0xFFFF)));
            const float dmin = __half2float(__ushort_as_half((unsigned short) (dm[r] >> 16)));
            float scl, ml, sch, mh;
            get_sm(2*j,   s0[r], s1[r], s2[r], scl, ml);
            get_sm(2*j+1, s0[r], s1[r], s2[r], sch, mh);
            // sum v*x = 256*(sum f*x - 0.5*sum x)
            acc[r] += d*256.f*(scl*(al - 0.5f*sxl) + sch*(ah - 0.5f*sxh)) - dmin*(ml*sxl + mh*sxh);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0 && row0 + r < N) y[row0 + r] = v;
    }
}


#define U2F(v) (__int_as_float(0x4B000000u | (v)) - 8388608.0f)  // exact for v < 2^23
template <int R, int NW, int MINB>
__global__ void __launch_bounds__(NW*32, MINB) gemv_q4k_v2(const block_q4_K * __restrict__ W, const float * __restrict__ x,
                                                       float * __restrict__ y, const int N, const int nb) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x*NW + threadIdx.x/32) * R;
    if (row0 >= N) return;
    const int sub = lane >> 3, s = lane & 7, j = s >> 1, l0 = (s & 1) * 16;
    const int hs = (j & 1) * 16;          // which uint16 of each scales word
    const bool hi_pair = j >= 2;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int ib = sub; ib < nb; ib += 4) {
        const float4 * xl = (const float4 *) (x + ib*QK_K + 64*j + l0);
        float4 xv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) { xv[i] = __ldg(xl + i); xv[4+i] = __ldg(xl + 8 + i); }
        float sxl = 0.f, sxh = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { sxl += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w); sxh += (xv[4+i].x + xv[4+i].y) + (xv[4+i].z + xv[4+i].w); }
        const float hsxl = 0.5f*sxl, hsxh = 0.5f*sxh;

        uint4 q[R]; uint32_t dm[R], s0[R], s1[R], s2[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, N - 1);
            const block_q4_K * b = W + (size_t) row*nb + ib;
            q[r]  = __ldg((const uint4 *) b->qs + s);
            dm[r] = __ldg((const uint32_t *) b);
            s0[r] = __ldg((const uint32_t *) b + 1);
            s1[r] = __ldg((const uint32_t *) b + 2);
            s2[r] = __ldg((const uint32_t *) b + 3);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t qq[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
            float al = 0.f, ah = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t tl = qq[w] & 0x0F0F0F0Fu;
                const uint32_t th = (qq[w] >> 4) & 0x0F0F0F0Fu;
                const float4 a = xv[w], c = xv[4+w];
                al = fmaf(NIB2F(tl,0), a.x, al); al = fmaf(NIB2F(tl,1), a.y, al); al = fmaf(NIB2F(tl,2), a.z, al); al = fmaf(NIB2F(tl,3), a.w, al);
                ah = fmaf(NIB2F(th,0), c.x, ah); ah = fmaf(NIB2F(th,1), c.y, ah); ah = fmaf(NIB2F(th,2), c.z, ah); ah = fmaf(NIB2F(th,3), c.w, ah);
            }
            // scales/mins of sub-blocks 2j, 2j+1 (llama.cpp's uint16 trick, branch-free)
            const uint32_t A = s0[r] >> hs, B = s1[r] >> hs, C = s2[r] >> hs;
            const uint32_t aux0 = hi_pair ? ((C & 0x0f0f) | ((A & 0xc0c0) >> 2))        : (A & 0x3f3f);
            const uint32_t aux1 = hi_pair ? (((C >> 4) & 0x0f0f) | ((B & 0xc0c0) >> 2)) : (B & 0x3f3f);
            const float scl = U2F(aux0 & 0xFF), sch = U2F((aux0 >> 8) & 0xFF);
            const float ml  = U2F(aux1 & 0xFF), mh  = U2F((aux1 >> 8) & 0xFF);
            const float d    = __half2float(__ushort_as_half((unsigned short) (dm[r] & 0xFFFF)));
            const float dmin = __half2float(__ushort_as_half((unsigned short) (dm[r] >> 16)));
            acc[r] = fmaf(d*256.f, fmaf(scl, al - hsxl, sch*(ah - hsxh)), fmaf(-dmin, fmaf(ml, sxl, mh*sxh), acc[r]));
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0 && row0 + r < N) y[row0 + r] = v;
    }
}

template <int R, int NW, int MINB>
static float run2(const block_q4_K * W, const float * x, float * y, int N, int nb, int iters) {
    const int warps = (N + R - 1) / R;
    const int grid = (warps + NW - 1) / NW;
    gemv_q4k_v2<R, NW, MINB><<<grid, NW*32>>>(W, x, y, N, nb);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) gemv_q4k_v2<R, NW, MINB><<<grid, NW*32>>>(W, x, y, N, nb);
    cudaEventRecord(b); CK(cudaEventSynchronize(b));
    float ms; cudaEventElapsedTime(&ms, a, b);
    return ms * 1000.f / iters;
}

template <int R, int NW>
static float run(const block_q4_K * W, const float * x, float * y, int N, int nb, int iters) {
    const int warps = (N + R - 1) / R;
    const int grid = (warps + NW - 1) / NW;
    gemv_q4k_kepler<R, NW><<<grid, NW*32>>>(W, x, y, N, nb);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) gemv_q4k_kepler<R, NW><<<grid, NW*32>>>(W, x, y, N, nb);
    cudaEventRecord(b); CK(cudaEventSynchronize(b));
    float ms; cudaEventElapsedTime(&ms, a, b);
    return ms * 1000.f / iters; // us
}

int main(int argc, char ** argv) {
    const int shapes[][2] = { {4096, 4096}, {4096, 12288}, {12288, 4096}, {2048, 512}, {512, 2048}, {4096, 248320} }; // K, N
    srand(1);
    for (auto & sh : shapes) {
        const int K = sh[0], N = sh[1], nb = K / QK_K;
        std::vector<block_q4_K> hW((size_t) N*nb);
        for (auto & b : hW) {
            b.d = f2h(0.001f + 0.002f*(rand()/(float)RAND_MAX)); b.dmin = f2h(0.002f*(rand()/(float)RAND_MAX));
            for (auto & c : b.scales) c = rand() & 0xFF;
            for (auto & c : b.qs) c = rand() & 0xFF;
        }
        std::vector<float> hx(K); for (auto & v : hx) v = 2.f*(rand()/(float)RAND_MAX) - 1.f;
        block_q4_K * dW; float * dx, * dy;
        CK(cudaMalloc(&dW, hW.size()*sizeof(block_q4_K))); CK(cudaMalloc(&dx, K*4)); CK(cudaMalloc(&dy, N*4));
        CK(cudaMemcpy(dW, hW.data(), hW.size()*sizeof(block_q4_K), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, hx.data(), K*4, cudaMemcpyHostToDevice));
        const int nref = N < 4096 ? N : 4096;
        std::vector<double> yr(nref); ref_gemv(hW.data(), hx.data(), yr.data(), nref, K);
        const double bytes = (double) hW.size()*sizeof(block_q4_K);
        const int iters = bytes > 1e8 ? 20 : 200;
        auto report = [&](const char * name, float us) {
            std::vector<float> hy(N); CK(cudaMemcpy(hy.data(), dy, N*4, cudaMemcpyDeviceToHost));
            double err = 0, mag = 0; for (int i = 0; i < nref; ++i) { err = fmax(err, fabs(hy[i] - yr[i])); mag = fmax(mag, fabs(yr[i])); }
            printf("K=%5d N=%6d %-11s %8.1f us %6.1f GB/s  maxerr/maxabs %.2e\n", K, N, name, us, bytes/us/1e3, err/mag);
            CK(cudaMemset(dy, 0, N*4));
        };
        report("v1 R4NW4", run<4,4>(dW, dx, dy, N, nb, iters));
        report("v2 R2NW4", run2<2,4,1>(dW, dx, dy, N, nb, iters));
        report("v2 R4NW4", run2<4,4,1>(dW, dx, dy, N, nb, iters));
        report("v2 R4NW2", run2<4,2,1>(dW, dx, dy, N, nb, iters));
        report("v2 R8NW2", run2<8,2,1>(dW, dx, dy, N, nb, iters));
        report("v2 R4NW4m4", run2<4,4,4>(dW, dx, dy, N, nb, iters));
        report("v2 R4NW8m2", run2<4,8,2>(dW, dx, dy, N, nb, iters));
        report("v2 R2NW8m4", run2<2,8,4>(dW, dx, dy, N, nb, iters));
        cudaFree(dW); cudaFree(dx); cudaFree(dy);
    }
}
