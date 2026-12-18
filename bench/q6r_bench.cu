// Microbench for Stage 3: Kepler linear 6-bit dense format (q6r)
// Layout per row (nb groups of 32 weights, K = 32*nb):
//   half d[nb]          (2*nb bytes, pre-multiplied by 256.0f -> d_eff = 256*d)
//   uint8_t ql[16*nb]   (16*nb bytes, 1x LDG.128 per 32 weights: low nibbles = w[0..15], high nibbles = w[16..31])
//   uint8_t qh[8*nb]    (8*nb bytes, 1x LDG.64 per 32 weights: 2 bits/weight)
// Total = 26 bytes / 32 weights = 6.50 bpw (-23.5% vs q8r 8.50 bpw).
// Unpack: LOP.AND + LOP.OR + PRMT(u, 0x3F000000) -> 0.5f + u/256.0f (ZERO I2F!), offset -0.625*sum(x) folded per group!
// build: /opt/llm/cuda-11.8/bin/nvcc -O3 -std=c++17 -arch=sm_35 -o q6r_bench q6r_bench.cu
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

static __device__ __forceinline__ float prmt_u6(uint32_t u, uint32_t sel) {
    // sel picks byte b of u into byte 2 of 0x3F000000 -> 0.5f + u_b / 256.0f (exact for u_b in 0..63)
    return __uint_as_float(__byte_perm(u, 0x3F000000u, sel));
}

// 2 threads per 32-weight group? Wait: 1 thread per 32-weight group (26 bytes) -> 32 lanes = 32 groups = 1024 weights!
// Or 2 warps = 64 groups = 2048 weights (x permanently in registers across persistent rows, like q8r_t2!).
// For K=2048 (nb=64): 2 warps x 32 lanes = 64 threads = 1 group/lane! Wait: 32 floats of x per lane is 32 regs for NC=1,
// 64 regs for NC=2. Even better: 4 warps = 128 threads -> 2 lanes per group (16 weights/lane, 16*NC floats of x/lane)!
// Lane pair: b = tid >> 1 (0..63), hb = tid & 1 (0 = weights 0..15 low nibbles + qh.x, 1 = weights 16..31 high nibbles + qh.y)!
// WAIT A SECOND! With hb=0 reading ql (16B) and qh.x (4B) and hb=1 reading ql (16B) and qh.y (4B):
// Both lanes read the SAME 16B ql (broadcast from L1/tex!), OR pack ql as [lo0..15 (8B)][hi0..15 (8B)] -> 1x LDG.64 per lane!
// Let's pack ql[16] as:
//   hb=0: 8 bytes ql_lo (weights 0..7 in low nib, 8..15 in high nib) + 4 bytes qh_lo (16x2 bits) = 12B (LDG.64 + LDG.32)
//   hb=1: 8 bytes ql_hi (weights 16..23 in low nib, 24..31 in high nib) + 4 bytes qh_hi = 12B
// Even cleaner: pack ql+qh into 12 bytes per half-group -> 24 bytes per group (contiguous!), or separate arrays!
// Let's test 1 lane per group (NC=1: 32 x regs, 1x LDG.128 + 1x LDG.64!) and 2 lanes per group (NC=1..3: 16*NC x regs)!

template <int NW, int RPW, int MINB, int NC>
__global__ void __launch_bounds__(NW * 32, MINB) kepler_gemv_q6r_2l(
        const char * __restrict__ W,
        const int64_t row_stride, // nb * 26 (wait: pad to 16B -> 2*nb scales + 16*nb ql + 8*nb qh; nb%8==0 -> 26*nb%16==0!)
        const int nrows,
        const int nb,
        const float * __restrict__ x,
        const int64_t sx,
        float * __restrict__ y,
        const int64_t sy) {
    // Requires NW * 16 == nb (e.g. nb=64 -> NW=4, nb=128 -> NW=8)
    __shared__ float red[2][NW][RPW * NC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int b  = warp * 16 + (lane >> 1);
    const int hb = lane & 1; // 0: weights 0..15, 1: weights 16..31

    // Load 16 floats of x per column + compute 0.625f * sum(x_half)
    float4 xv[NC][4];
    float  sx0[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 * xp = (const float4 *) (x + c * sx + b * 32 + hb * 16);
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xv[c][i] = __ldg(xp + i);
            s += (xv[c][i].x + xv[c][i].y) + (xv[c][i].z + xv[c][i].w);
        }
        sx0[c] = 0.625f * s;
    }

    const int64_t ql_off = 2 * nb + (int64_t) b * 16 + hb * 8;
    const int64_t qh_off = 18 * nb + (int64_t) b * 8 + hb * 4;

    const int ngroups = (nrows + RPW - 1) / RPW;
    int buf = 0;
    for (int g = blockIdx.x; g < ngroups; g += gridDim.x) {
        const int row0 = g * RPW;
        float acc[RPW * NC];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const char * rp = W + (int64_t) min(row0 + r, nrows - 1) * row_stride;
            const float d = __half2float(__ldg((const half *) rp + b));
            const uint2 ql = __ldg((const uint2 *) (rp + ql_off));
            const uint32_t qh = __ldg((const uint32_t *) (rp + qh_off));

            // 4 words of 4 u6 bytes each:
            // w0 (weights 0..3):  (ql.x & 0x0F0F0F0F) | ((qh << 4) & 0x30303030)
            // w1 (weights 4..7):  (ql.y & 0x0F0F0F0F) | ((qh << 2) & 0x30303030)
            // w2 (weights 8..11): ((ql.x >> 4) & 0x0F0F0F0F) | (qh & 0x30303030)
            // w3 (weights 12..15):((ql.y >> 4) & 0x0F0F0F0F) | ((qh >> 2) & 0x30303030)
            const uint32_t u[4] = {
                (ql.x & 0x0F0F0F0Fu)        | ((qh << 4) & 0x30303030u),
                (ql.y & 0x0F0F0F0Fu)        | ((qh << 2) & 0x30303030u),
                ((ql.x >> 4) & 0x0F0F0F0Fu) | (qh        & 0x30303030u),
                ((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u),
            };
            float s[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) s[c] = -sx0[c];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float f0 = prmt_u6(u[i], 0x7054u); // byte 3=0x3F(7), byte 2=u.b0(0), byte 1=0(5), byte 0=0(4)
                const float f1 = prmt_u6(u[i], 0x7154u);
                const float f2 = prmt_u6(u[i], 0x7254u);
                const float f3 = prmt_u6(u[i], 0x7354u);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s[c] = fmaf(f0, xv[c][i].x, s[c]);
                    s[c] = fmaf(f1, xv[c][i].y, s[c]);
                    s[c] = fmaf(f2, xv[c][i].z, s[c]);
                    s[c] = fmaf(f3, xv[c][i].w, s[c]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                acc[r * NC + c] = d * s[c];
            }
        }

        // Warp reduce RPW*NC values (for RPW*NC <= 16)
        constexpr int VP = RPW * NC;
        int len = VP;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            if (len > 1) {
                const bool up = lane & o;
                const int h = len >> 1;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (i < h) {
                        const float send = up ? acc[i] : acc[i + h];
                        const float keep = up ? acc[i + h] : acc[i];
                        acc[i] = keep + __shfl_xor_sync(0xffffffff, send, o, 32);
                    }
                }
                len = h;
            } else {
                acc[0] += __shfl_xor_sync(0xffffffff, acc[0], o, 32);
            }
        }
        constexpr int SP = 32 / VP;
        if (lane % SP == 0) red[buf][warp][lane / SP] = acc[0];
        __syncthreads();
        if (tid < VP) {
            const int rr = tid / NC, cc = tid % NC;
            if (row0 + rr < nrows) {
                float u = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) u += red[buf][w][tid];
                y[cc * sy + row0 + rr] = u;
            }
        }
        buf ^= 1;
    }
}

template <typename F> float tgraph(cudaStream_t s, F launch) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 100; ++i) launch();
    CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
    float best = 1e9f;
    for (int r = 0; r < 5; ++r) {
        cudaEventRecord(a, s); cudaGraphLaunch(ge, s); cudaEventRecord(b, s); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); best = fminf(best, ms);
    }
    CK(cudaGetLastError());
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaEventDestroy(a); cudaEventDestroy(b);
    return 1000.0f * best / 100.0f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (exp << 10) | ((mant + 0x1000u) >> 13));
}
static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t u = (exp == 0) ? sign : (sign | ((uint32_t)(exp - 15 + 127) << 23) | (mant << 13));
    float f; memcpy(&f, &u, 4); return f;
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    const int nrows = 6144, K = 2048, nb = K / 32;
    const int64_t rs = nb * 26;
    printf("dev %d (%s, cc %d.%d) q6r [%d x %d] (%.2f MB vs %.2f MB q8r)\n",
           dev, prop.name, prop.major, prop.minor, nrows, K, (double)nrows*rs/1e6, (double)nrows*nb*34/1e6);

    std::vector<uint8_t> hW((size_t)nrows * rs, 0);
    std::vector<float> hX(4 * K), ref(4 * nrows, 0.f);
    srand(42);
    for (auto & v : hX) v = (rand()%2001 - 1000) / 1000.f;
    for (int r = 0; r < nrows; ++r) {
        uint8_t * row = hW.data() + (size_t)r * rs;
        uint16_t * ds = (uint16_t *)row;
        uint8_t * ql_base = row + 2 * nb;
        uint8_t * qh_base = row + 18 * nb;
        for (int b = 0; b < nb; ++b) {
            float d_raw = (1 + (rand()%50)) / 1000.f;
            uint16_t dh = f32_to_f16(d_raw * 256.0f);
            ds[b] = dh;
            float d_eff = f16_to_f32(dh) / 256.0f;
            for (int hb = 0; hb < 2; ++hb) {
                uint8_t u6[16];
                for (int i = 0; i < 16; ++i) u6[i] = rand() % 64;
                uint8_t * ql = ql_base + b * 16 + hb * 8;
                uint32_t qh = 0;
                for (int i = 0; i < 8; ++i) {
                    ql[i] = (u6[i] & 0x0F) | ((u6[i + 8] & 0x0F) << 4);
                }
                for (int i = 0; i < 4; ++i) {
                    uint8_t b0 = (u6[i]      >> 4) & 3;
                    uint8_t b1 = (u6[i + 4]  >> 4) & 3;
                    uint8_t b2 = (u6[i + 8]  >> 4) & 3;
                    uint8_t b3 = (u6[i + 12] >> 4) & 3;
                    uint8_t packed = b0 | (b1 << 2) | (b2 << 4) | (b3 << 6);
                    qh |= ((uint32_t)packed) << (8 * i);
                }
                memcpy(qh_base + b * 8 + hb * 4, &qh, 4);
                for (int c = 0; c < 4; ++c) {
                    for (int i = 0; i < 16; ++i) {
                        ref[c * nrows + r] += d_eff * (float)((int)u6[i] - 32) * hX[c * K + b * 32 + hb * 16 + i];
                    }
                }
            }
        }
    }
    char * dW; float * dX, * dY;
    CK(cudaMalloc(&dW, hW.size())); CK(cudaMalloc(&dX, 4 * K * 4)); CK(cudaMalloc(&dY, 4 * nrows * 4));
    CK(cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dX, hX.data(), 4 * K * 4, cudaMemcpyHostToDevice));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    const int nsm = prop.multiProcessorCount;

    auto run = [&](auto nc_tag, auto rpw_tag, auto mb_tag) {
        constexpr int NC = decltype(nc_tag)::value;
        constexpr int RPW = decltype(rpw_tag)::value;
        constexpr int MB = decltype(mb_tag)::value;
        const int ng = (nrows + RPW - 1) / RPW;
        const int grid = std::min(ng, nsm * MB);
        float us = tgraph(st, [&]{ kepler_gemv_q6r_2l<4, RPW, MB, NC><<<grid, 128, 0, st>>>(dW, rs, nrows, nb, dX, K, dY, nrows); });
        std::vector<float> out(NC * nrows);
        CK(cudaMemcpy(out.data(), dY, NC * nrows * 4, cudaMemcpyDeviceToHost));
        float me = 0.f;
        for (int i = 0; i < NC * nrows; ++i) me = fmaxf(me, fabsf(out[i] - ref[i]));
        printf("  NC=%d RPW=%d MINB=%d: %6.2f us  (%.1f GB/s)  max_err=%.2e\n", NC, RPW, MB, us, ((double)nrows*rs/1e9)/(us/1e6), me);
    };
    run(std::integral_constant<int,1>{}, std::integral_constant<int,8>{}, std::integral_constant<int,6>{});
    run(std::integral_constant<int,1>{}, std::integral_constant<int,16>{}, std::integral_constant<int,6>{});
    run(std::integral_constant<int,2>{}, std::integral_constant<int,8>{}, std::integral_constant<int,6>{});
    run(std::integral_constant<int,3>{}, std::integral_constant<int,4>{}, std::integral_constant<int,4>{});
    run(std::integral_constant<int,4>{}, std::integral_constant<int,4>{}, std::integral_constant<int,4>{});
    return 0;
}
