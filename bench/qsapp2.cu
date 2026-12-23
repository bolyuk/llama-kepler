// Sparse QSA attention for the prefill: one query, 8 heads that share a K/V head, ~2051 cells from a list, K/V in q8_0.
// Production (flash_attn_tile<256,256,1,8>) re-reads K, V and Q from shared memory for every head. Here a warp holds the 256 dims
// of HW heads in registers (8 dims per lane) and decodes K / V straight from global memory once for all of them.
// build: nvcc -O3 -arch=sm_35 qsapp.cu -o qsapp ; usage: qsapp [device] [queries] [cells]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_fp16.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
constexpr int D = 256, NH = 8, ROWB = 272;

// 8 consecutive dims of a q8_0 row for this lane
__device__ __forceinline__ void load8(const char * row, int lane, uint32_t & w0, uint32_t & w1, uint32_t & w2, float & d) {
    const int b = lane >> 2, off = 34*b + 2 + 8*(lane & 3), i = off >> 2;
    const uint32_t * p = (const uint32_t *) row + i;
    w0 = __ldg(p); w1 = __ldg(p + 1); w2 = __ldg(p + ((off & 2) ? 2 : 1));
    d = __half2float(__ldg((const __half *) row + 17*b));
}
__device__ __forceinline__ void dec8(float * x, uint32_t w0, uint32_t w1, uint32_t w2, float d, int sel) {
    const uint32_t lo = __byte_perm(w0, w1, sel) ^ 0x80808080u, hi = __byte_perm(w1, w2, sel) ^ 0x80808080u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i]     = (__uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7440 + i)) - 8388736.0f)*d;
        x[i + 4] = (__uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7440 + i)) - 8388736.0f)*d;
    }
}

// s[j] summed over the 32 lanes ends up in s[0] of lane j
template <int H> __device__ __forceinline__ void scatter(float * s, int lane) {
    const bool up = lane & H;
#pragma unroll
    for (int i = 0; i < H; ++i) {
        const float x = s[i], y = s[i + H];
        s[i] = (up ? y : x) + __shfl_xor(up ? x : y, H);
    }
    scatter<H/2>(s, lane);
}
template <> __device__ __forceinline__ void scatter<0>(float *, int) {}

template <int HW, int KW, int KB, int VB, int MB>
__global__ void __launch_bounds__(32*KW*(NH/HW), MB) qsa_pp(const float * Qg, const char * K, const char * V, const int * rows, int cap, float * dst, float scale) {
    constexpr int NB = 32, KK = KB, NS = KB*HW, HG = NH/HW, NT = 32*KW*HG;
    __shared__ float A[KW][NH][D];           // Q in A[0], later the partial results
    __shared__ float P[KW][NH/4][NB][4];     // scores, then probabilities
    __shared__ float M[KW][NH], S[KW][NH];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, kw = w / HG, hg = w % HG;
    const float * Q = Qg + (size_t) blockIdx.x*NH*D;
    for (int i = threadIdx.x; i < NH*D/4; i += NT) {
        float4 q = __ldg((const float4 *) Q + i); q.x *= scale; q.y *= scale; q.z *= scale; q.w *= scale;
        ((float4 *) A)[i] = q;
    }
    __syncthreads();
    rows += (size_t) blockIdx.x*(cap + 1);
    const int n = rows[cap];
    const int sel = ((lane >> 2) & 1) ? 0x3210 : 0x5432; // odd blocks start at a word
    float acc[HW][8], mx[HW], sm[HW];
#pragma unroll
    for (int h = 0; h < HW; ++h) { mx[h] = -1e30f; sm[h] = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[h][i] = 0; }
    for (int k0 = kw*NB; k0 < n; k0 += KW*NB) {
        {
            float q[HW][8];
#pragma unroll
            for (int h = 0; h < HW; ++h) {
                const float4 * qp = (const float4 *) &A[0][hg*HW + h][lane*8]; const float4 a = qp[0], b = qp[1];
                q[h][0]=a.x; q[h][1]=a.y; q[h][2]=a.z; q[h][3]=a.w; q[h][4]=b.x; q[h][5]=b.y; q[h][6]=b.z; q[h][7]=b.w;
            }
            for (int k1 = 0; k1 < NB; k1 += KK) {
                uint32_t a[KK], b[KK], c[KK]; float d[KK], s[NS];
#pragma unroll
                for (int k = 0; k < KK; ++k) load8(K + (size_t) rows[min(k0 + k1 + k, n - 1)]*ROWB, lane, a[k], b[k], c[k], d[k]);
#pragma unroll
                for (int k = 0; k < KK; ++k) {
                    float x[8]; dec8(x, a[k], b[k], c[k], d[k], sel);
#pragma unroll
                    for (int h = 0; h < HW; ++h) {
                        float t = q[h][0]*x[0];
#pragma unroll
                        for (int i = 1; i < 8; ++i) t += q[h][i]*x[i];
                        s[k*HW + h] = t;
                    }
                }
                scatter<NS/2>(s, lane);
#pragma unroll
                for (int o = NS; o < 32; o <<= 1) s[0] += __shfl_xor(s[0], o);
                const int h = lane % HW, k = (lane % NS) / HW;
                if (lane < NS) P[kw][(hg*HW + h)/4][k1 + k][h & 3] = s[0];
            }
        }
        // softmax over the batch, lane = key
#pragma unroll
        for (int g = 0; g < HW/4; ++g) {
            float4 v4 = *(const float4 *) P[kw][hg*(HW/4) + g][lane]; float v[4] = { v4.x, v4.y, v4.z, v4.w };
            const bool ok = k0 + lane < n;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int h = g*4 + j;
                float m = ok ? v[j] : -1e30f;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
                m = fmaxf(m, mx[h]);
                const float r = expf(mx[h] - m); mx[h] = m;
                float p = ok ? expf(v[j] - m) : 0.0f; v[j] = p;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) p += __shfl_xor(p, o);
                sm[h] = sm[h]*r + p;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[h][i] *= r;
            }
            *(float4 *) P[kw][hg*(HW/4) + g][lane] = make_float4(v[0], v[1], v[2], v[3]);
        }
        for (int k1 = 0; k1 < NB; k1 += VB) {
            uint32_t a[VB], b[VB], c[VB]; float d[VB];
            if (k0 + k1 >= n) break;
#pragma unroll
            for (int k = 0; k < VB; ++k) load8(V + (size_t) rows[min(k0 + k1 + k, n - 1)]*ROWB, lane, a[k], b[k], c[k], d[k]);
#pragma unroll
            for (int k = 0; k < VB; ++k) {
                float x[8]; dec8(x, a[k], b[k], c[k], d[k], sel);
#pragma unroll
                for (int g = 0; g < HW/4; ++g) {
                    const float4 p = *(const float4 *) P[kw][hg*(HW/4) + g][k1 + k];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[g*4 + 0][i] += p.x*x[i]; acc[g*4 + 1][i] += p.y*x[i]; acc[g*4 + 2][i] += p.z*x[i]; acc[g*4 + 3][i] += p.w*x[i];
                    }
                }
            }
        }
    }
    __syncthreads(); // Q is not needed any more
#pragma unroll
    for (int h = 0; h < HW; ++h) {
        float4 * o = (float4 *) &A[kw][hg*HW + h][lane*8];
        o[0] = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]); o[1] = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
        if (lane == 0) { M[kw][hg*HW + h] = mx[h]; S[kw][hg*HW + h] = sm[h]; }
    }
    __syncthreads();
    dst += (size_t) blockIdx.x*NH*D;
    for (int i = threadIdx.x; i < NH*D/4; i += NT) {
        const int h = i/(D/4), j = i % (D/4);
        float m = M[0][h], t = 0; float4 r = {0, 0, 0, 0};
#pragma unroll
        for (int k = 1; k < KW; ++k) m = fmaxf(m, M[k][h]);
#pragma unroll
        for (int k = 0; k < KW; ++k) {
            const float f = expf(M[k][h] - m); const float4 x = ((const float4 *) A[k][h])[j];
            t += f*S[k][h]; r.x += f*x.x; r.y += f*x.y; r.z += f*x.z; r.w += f*x.w;
        }
        const float f = 1.0f/t;
        ((float4 *) dst)[i] = make_float4(r.x*f, r.y*f, r.z*f, r.w*f);
    }
}


// 4 consecutive dims
__device__ __forceinline__ void load4(const char * row, int dim, uint32_t & w0, uint32_t & w1, float & d) {
    const int b = dim >> 5, off = 34*b + 2 + (dim & 31);
    const uint32_t * p = (const uint32_t *) row + (off >> 2);
    w0 = __ldg(p); w1 = __ldg(p + ((off & 2) ? 1 : 0));
    d = __half2float(__ldg((const __half *) row + 17*b));
}
__device__ __forceinline__ void dec4(float * x, uint32_t w0, uint32_t w1, float d, int sel) {
    const uint32_t lo = __byte_perm(w0, w1, sel) ^ 0x80808080u;
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = (__uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7440 + i)) - 8388736.0f)*d;
}
// a warp has 4 heads x 128 dims, 4 warps per block; the two halves of the dims add their scores through shared memory
template <int KB, int VB, int NB, int MB>
__global__ void __launch_bounds__(128, MB) qsa_pp2(const float * Qg, const char * K, const char * V, const int * rows, int cap, float * dst, float scale) {
    constexpr int NS = KB*4, NL = NB/32;
    __shared__ float A[NH][D];
    __shared__ float R[2][2][2][NB][4]; // [buffer][heads][dims][cell][head]
    __shared__ float P[2][2][NB][4];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, hg = w >> 1, dh = w & 1, dim = dh*128 + lane*4;
    const float * Q = Qg + (size_t) blockIdx.x*NH*D;
    for (int i = threadIdx.x; i < NH*D/4; i += 128) {
        float4 q = __ldg((const float4 *) Q + i); q.x *= scale; q.y *= scale; q.z *= scale; q.w *= scale; ((float4 *) A)[i] = q;
    }
    __syncthreads();
    rows += (size_t) blockIdx.x*(cap + 1);
    const int n = rows[cap], sel = ((dim >> 5) & 1) ? 0x3210 : 0x5432;
    float acc[4][4], mx[4], sm[4]; int buf = 0;
#pragma unroll
    for (int h = 0; h < 4; ++h) { mx[h] = -1e30f; sm[h] = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0; }
    for (int k0 = 0; k0 < n; k0 += NB, buf ^= 1) {
        {
            float q[4][4];
#pragma unroll
            for (int h = 0; h < 4; ++h) { const float4 a = *(const float4 *) &A[hg*4 + h][dim]; q[h][0]=a.x; q[h][1]=a.y; q[h][2]=a.z; q[h][3]=a.w; }
            for (int k1 = 0; k1 < NB; k1 += KB) {
                uint32_t a[KB], b[KB]; float d[KB], s[NS];
#pragma unroll
                for (int k = 0; k < KB; ++k) load4(K + (size_t) rows[min(k0 + k1 + k, n - 1)]*ROWB, dim, a[k], b[k], d[k]);
#pragma unroll
                for (int k = 0; k < KB; ++k) {
                    float x[4]; dec4(x, a[k], b[k], d[k], sel);
#pragma unroll
                    for (int h = 0; h < 4; ++h) s[k*4 + h] = q[h][0]*x[0] + q[h][1]*x[1] + q[h][2]*x[2] + q[h][3]*x[3];
                }
                scatter<NS/2>(s, lane);
#pragma unroll
                for (int o = NS; o < 32; o <<= 1) s[0] += __shfl_xor(s[0], o);
                if (lane < NS) R[buf][hg][dh][k1 + lane/4][lane & 3] = s[0];
            }
        }
        __syncthreads();
        {
            float v[NL][4];
#pragma unroll
            for (int l = 0; l < NL; ++l) {
                const float4 a = *(const float4 *) R[buf][hg][0][l*32 + lane], b = *(const float4 *) R[buf][hg][1][l*32 + lane];
                v[l][0] = a.x + b.x; v[l][1] = a.y + b.y; v[l][2] = a.z + b.z; v[l][3] = a.w + b.w;
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float m = mx[h];
#pragma unroll
                for (int l = 0; l < NL; ++l) if (k0 + l*32 + lane < n) m = fmaxf(m, v[l][h]);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
                const float r = expf(mx[h] - m); mx[h] = m;
                float p = 0;
#pragma unroll
                for (int l = 0; l < NL; ++l) { v[l][h] = k0 + l*32 + lane < n ? expf(v[l][h] - m) : 0.0f; p += v[l][h]; }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) p += __shfl_xor(p, o);
                sm[h] = sm[h]*r + p;
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[h][i] *= r;
            }
#pragma unroll
            for (int l = 0; l < NL; ++l) *(float4 *) P[hg][dh][l*32 + lane] = make_float4(v[l][0], v[l][1], v[l][2], v[l][3]);
        }
        for (int k1 = 0; k1 < NB && k0 + k1 < n; k1 += VB) {
            uint32_t a[VB], b[VB]; float d[VB];
#pragma unroll
            for (int k = 0; k < VB; ++k) load4(V + (size_t) rows[min(k0 + k1 + k, n - 1)]*ROWB, dim, a[k], b[k], d[k]);
#pragma unroll
            for (int k = 0; k < VB; ++k) {
                float x[4]; dec4(x, a[k], b[k], d[k], sel);
                const float4 p = *(const float4 *) P[hg][dh][k1 + k];
#pragma unroll
                for (int i = 0; i < 4; ++i) { acc[0][i] += p.x*x[i]; acc[1][i] += p.y*x[i]; acc[2][i] += p.z*x[i]; acc[3][i] += p.w*x[i]; }
            }
        }
    }
    dst += (size_t) blockIdx.x*NH*D + hg*4*D + dim;
#pragma unroll
    for (int h = 0; h < 4; ++h) { const float f = 1.0f/sm[h]; *(float4 *) (dst + h*D) = make_float4(acc[h][0]*f, acc[h][1]*f, acc[h][2]*f, acc[h][3]*f); }
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0, nq = argc > 2 ? atoi(argv[2]) : 1024, nc = argc > 3 ? atoi(argv[3]) : 43008, cap = 2051;
    CK(cudaSetDevice(dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev)); printf("%s cc %d.%d\n", pr.name, pr.major, pr.minor);
    std::vector<char> hk((size_t) nc*ROWB), hv(hk.size()); std::vector<float> hq((size_t) nq*NH*D); std::vector<int> hr((size_t) nq*(cap + 1));
    srand(1); auto rnd = [] { return rand()/(float) RAND_MAX; };
    auto fill = [&](std::vector<char> & x) { for (size_t b = 0; b < x.size()/34; ++b) {
        __half h = __float2half(0.02f*(0.5f + rnd())); memcpy(&x[b*34], &h, 2); for (int i = 0; i < 32; ++i) x[b*34 + 2 + i] = (char) (rand() % 255 - 127); } };
    fill(hk); fill(hv); for (auto & x : hq) x = rnd() - 0.5f;
    std::vector<int> pool(nc/4); for (int i = 0; i < nc/4; ++i) pool[i] = i;
    for (int q = 0; q < nq; ++q) {
        if (q % 16 == 0) for (int i = 0; i < 512; ++i) std::swap(pool[i], pool[i + rand() % (nc/4 - i)]);
        for (int i = 0; i < 24; ++i) std::swap(pool[rand() % 512], pool[512 + rand() % (nc/4 - 512)]); // neighbours share most pools
        std::vector<int> s(pool.begin(), pool.begin() + 512); std::sort(s.begin(), s.end());
        int * r = &hr[(size_t) q*(cap + 1)]; for (int i = 0; i < 2048; ++i) r[i] = s[i/4]*4 + i % 4; for (int i = 2048; i < cap; ++i) r[i] = i - 2048;
        r[cap] = cap - q % 4;
    }
    char * K, * V; float * Q, * O; int * R;
    CK(cudaMalloc(&K, hk.size())); CK(cudaMalloc(&V, hv.size())); CK(cudaMalloc(&Q, hq.size()*4)); CK(cudaMalloc(&O, hq.size()*4)); CK(cudaMalloc(&R, hr.size()*4));
    CK(cudaMemcpy(K, hk.data(), hk.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(V, hv.data(), hv.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(Q, hq.data(), hq.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(R, hr.data(), hr.size()*4, cudaMemcpyHostToDevice));
    const float scale = 1.0f/16; const int cq[3] = { 0, nq/2 + 1, nq - 1 }; std::vector<double> ref(3*NH*D);
    for (int c = 0; c < 3; ++c) for (int h = 0; h < NH; ++h) {
        const int * r = &hr[(size_t) cq[c]*(cap + 1)]; const int n = r[cap]; std::vector<double> s(n); double m = -1e300, t = 0;
        auto val = [](const std::vector<char> & x, int row, int i) { half d; memcpy(&d, &x[(size_t) row*ROWB + i/32*34], 2); return (double) __half2float(d)*x[(size_t) row*ROWB + i/32*34 + 2 + i % 32]; };
        for (int k = 0; k < n; ++k) { double a = 0; for (int i = 0; i < D; ++i) a += val(hk, r[k], i)*hq[((size_t) cq[c]*NH + h)*D + i]*scale; s[k] = a; m = std::max(m, a); }
        double * o = &ref[(c*NH + h)*D]; for (int k = 0; k < n; ++k) { const double p = exp(s[k] - m); t += p; for (int i = 0; i < D; ++i) o[i] += p*val(hv, r[k], i); }
        for (int i = 0; i < D; ++i) o[i] /= t;
    }
    std::vector<float> ho(hq.size()); cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
#define RUN2(KB, VB, NB, MB) do { CK(cudaMemset(O, 0, hq.size()*4)); float best = 1e9; \
    for (int i = 0; i < 4; ++i) { CK(cudaEventRecord(e0)); qsa_pp2<KB, VB, NB, MB><<<nq, 128>>>(Q, K, V, R, cap, O, scale); CK(cudaGetLastError()); \
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float t; CK(cudaEventElapsedTime(&t, e0, e1)); best = std::min(best, t); } \
    CK(cudaMemcpy(ho.data(), O, hq.size()*4, cudaMemcpyDeviceToHost)); double er = 0, no = 0; \
    for (int c = 0; c < 3; ++c) for (int i = 0; i < NH*D; ++i) { const double x = ref[c*NH*D + i], d = x - ho[(size_t) cq[c]*NH*D + i]; er += d*d; no += x*x; } \
    printf("half dims, keys %d, values %d, batch %d, blocks %d: %7.2f ms, rel err %.1e\n", KB, VB, NB, MB, best, sqrt(er/no)); fflush(stdout); } while (0)
#define RUN(HW, KW, KB, VB, MB) do { CK(cudaMemset(O, 0, hq.size()*4)); float best = 1e9; \
    for (int i = 0; i < 4; ++i) { CK(cudaEventRecord(e0)); qsa_pp<HW, KW, KB, VB, MB><<<nq, 32*KW*(NH/HW)>>>(Q, K, V, R, cap, O, scale); CK(cudaGetLastError()); \
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float t; CK(cudaEventElapsedTime(&t, e0, e1)); best = std::min(best, t); } \
    CK(cudaMemcpy(ho.data(), O, hq.size()*4, cudaMemcpyDeviceToHost)); double er = 0, no = 0; \
    for (int c = 0; c < 3; ++c) for (int i = 0; i < NH*D; ++i) { const double x = ref[c*NH*D + i], d = x - ho[(size_t) cq[c]*NH*D + i]; er += d*d; no += x*x; } \
    printf("heads/warp %d, key warps %d, keys %d, values %d, blocks %d: %7.2f ms, rel err %.1e\n", HW, KW, KB, VB, MB, best, sqrt(er/no)); fflush(stdout); } while (0)
    RUN(4, 1, 4, 4, 8);
    RUN2(4, 4, 32, 4); RUN2(4, 4, 32, 5); RUN2(4, 4, 32, 6); RUN2(4, 4, 32, 8); RUN2(8, 4, 32, 5); RUN2(8, 8, 32, 5); RUN2(8, 4, 64, 5); RUN2(4, 4, 64, 5); RUN2(4, 4, 64, 6); RUN2(8, 8, 64, 4);
    return 0;
}
