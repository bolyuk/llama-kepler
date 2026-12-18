// Microbench v2 for PLAN item 5: Kepler QSA sparse decode kernel (D=256, GQA=8, F16 K/V, ~2112 listed rows)
// Collaborative B=4 row staging into double-buffered shared memory (4 warps load K[0..3], 4 warps load V[0..3] ->
// 1x DRAM fetch shared across all 8 GQA heads, 8x LDG.128 in flight, 1x m_new rescaling per 4 rows).
// build: /opt/llm/cuda-11.8/bin/nvcc -O3 -std=c++17 -arch=sm_35 -o qsa_dec_v2 qsa_dec_v2.cu
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr int D = 256;
constexpr int GQA = 8;
constexpr float LOG2E = 1.4426950408889634f;

static __device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
static __device__ __forceinline__ float h2f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}
static __device__ __forceinline__ float ex2_approx(float x) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// B = 4 rows staged collaboratively per iteration: 8 warps = 4 K rows + 4 V rows
template <int NSPLITS, int MINB>
__global__ void __launch_bounds__(256, MINB) kepler_qsa_dec_split_v2(
        const float4 * __restrict__ Q4,      // [GQA, D/4]
        const uint4  * __restrict__ K_u4,    // [n_kv, D/8] (F16)
        const uint4  * __restrict__ V_u4,    // [n_kv, D/8] (F16)
        const int32_t * __restrict__ rows,   // [n_rows]
        const int n_rows,
        const float scale_log2e,
        float4 * __restrict__ tmp_o,         // [NSPLITS, GQA, D/4]
        float2 * __restrict__ tmp_ml) {      // [NSPLITS, GQA]
    __shared__ uint4 sm_kv[2][8][32]; // [buf][0..3=K, 4..7=V][lane] = 8192 bytes (4-6 CTAs/SM!)
    __shared__ int   sm_ok[2][4];

    const int sp   = blockIdx.x;
    const int head = threadIdx.y; // 0..7
    const int lane = threadIdx.x; // 0..31

    const float4 q0_raw = __ldg(Q4 + head * (D / 4) + 2 * lane);
    const float4 q1_raw = __ldg(Q4 + head * (D / 4) + 2 * lane + 1);
    const float4 q0 = make_float4(q0_raw.x * scale_log2e, q0_raw.y * scale_log2e, q0_raw.z * scale_log2e, q0_raw.w * scale_log2e);
    const float4 q1 = make_float4(q1_raw.x * scale_log2e, q1_raw.y * scale_log2e, q1_raw.z * scale_log2e, q1_raw.w * scale_log2e);

    float4 o0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 o1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float m = -1e30f;
    float l = 0.0f;

    const int r0 = (n_rows * sp) / NSPLITS;
    const int r1 = (n_rows * (sp + 1)) / NSPLITS;
    const int is_v = head >> 2; // 0 for K (warps 0..3), 1 for V (warps 4..7)
    const int slot = head & 3;  // 0..3

    auto load_tile = [&](int base, int buf) {
        const int idx = base + slot;
        const int row = idx < r1 ? __ldg(rows + idx) : -1;
        if (is_v == 0 && lane == 0) {
            sm_ok[buf][slot] = row >= 0 ? 1 : 0;
        }
        if (row >= 0) {
            const uint4 * src = is_v ? V_u4 : K_u4;
            sm_kv[buf][head][lane] = __ldg(src + (size_t) row * (D / 8) + lane);
        }
    };

    int cur = 0;
    if (r0 < r1) {
        load_tile(r0, 0);
        __syncthreads();
    }

    for (int base = r0; base < r1; base += 4) {
        const int nxt = cur ^ 1;
        uint4 pref_v = make_uint4(0, 0, 0, 0);
        int pref_ok = 0;
        if (base + 4 < r1) {
            const int idx = base + 4 + slot;
            const int row = idx < r1 ? __ldg(rows + idx) : -1;
            pref_ok = row >= 0 ? 1 : 0;
            if (row >= 0) {
                const uint4 * src = is_v ? V_u4 : K_u4;
                pref_v = __ldg(src + (size_t) row * (D / 8) + lane);
            }
        }

        // Compute 4 dots from sm_kv[cur][0..3]
        float d4[4];
        int ok4[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            ok4[b] = sm_ok[cur][b];
            if (ok4[b]) {
                const uint4 kh = sm_kv[cur][b][lane];
                float dot = 0.f;
                dot = fmaf(q0.x, h2f(kh.x & 0xFFFFu), dot);
                dot = fmaf(q0.y, h2f(kh.x >> 16),     dot);
                dot = fmaf(q0.z, h2f(kh.y & 0xFFFFu), dot);
                dot = fmaf(q0.w, h2f(kh.y >> 16),     dot);
                dot = fmaf(q1.x, h2f(kh.z & 0xFFFFu), dot);
                dot = fmaf(q1.y, h2f(kh.z >> 16),     dot);
                dot = fmaf(q1.z, h2f(kh.w & 0xFFFFu), dot);
                dot = fmaf(q1.w, h2f(kh.w >> 16),     dot);
                d4[b] = wsum(dot);
            } else {
                d4[b] = -1e30f;
            }
        }

        // Single rescaling for all 4 rows!
        const float m_tile = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
        if (m_tile > -1e29f) {
            const float m_new = fmaxf(m, m_tile);
            const float alpha = ex2_approx(m - m_new);
            o0.x *= alpha; o0.y *= alpha; o0.z *= alpha; o0.w *= alpha;
            o1.x *= alpha; o1.y *= alpha; o1.z *= alpha; o1.w *= alpha;
            l *= alpha;
            m = m_new;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (ok4[b]) {
                    const float p = ex2_approx(d4[b] - m_new);
                    l += p;
                    const uint4 vh = sm_kv[cur][4 + b][lane];
                    o0.x = fmaf(p, h2f(vh.x & 0xFFFFu), o0.x);
                    o0.y = fmaf(p, h2f(vh.x >> 16),     o0.y);
                    o0.z = fmaf(p, h2f(vh.y & 0xFFFFu), o0.z);
                    o0.w = fmaf(p, h2f(vh.y >> 16),     o0.w);
                    o1.x = fmaf(p, h2f(vh.z & 0xFFFFu), o1.x);
                    o1.y = fmaf(p, h2f(vh.z >> 16),     o1.y);
                    o1.z = fmaf(p, h2f(vh.w & 0xFFFFu), o1.z);
                    o1.w = fmaf(p, h2f(vh.w >> 16),     o1.w);
                }
            }
        }

        if (base + 4 < r1) {
            if (is_v == 0 && lane == 0) {
                sm_ok[nxt][slot] = pref_ok;
            }
            if (pref_ok) {
                sm_kv[nxt][head][lane] = pref_v;
            }
            __syncthreads();
            cur = nxt;
        }
    }

    tmp_o[(sp * GQA + head) * (D / 4) + 2 * lane]     = o0;
    tmp_o[(sp * GQA + head) * (D / 4) + 2 * lane + 1] = o1;
    if (lane == 0) {
        tmp_ml[sp * GQA + head] = make_float2(m, l);
    }
}

template <int NSPLITS>
__global__ void __launch_bounds__(256) kepler_qsa_dec_merge(
        const float  * __restrict__ tmp_o,   // [NSPLITS, GQA, D]
        const float2 * __restrict__ tmp_ml,  // [NSPLITS, GQA]
        float * __restrict__ dst) {          // [GQA, D]
    const int head = blockIdx.x;
    const int d    = threadIdx.x; // 0..255
    __shared__ float sm[NSPLITS];
    __shared__ float sl[NSPLITS];
    if (d < NSPLITS) {
        const float2 ml = tmp_ml[d * GQA + head];
        sm[d] = ml.x;
        sl[d] = ml.y;
    }
    __syncthreads();
    float mmax = -1e30f;
#pragma unroll
    for (int s = 0; s < NSPLITS; ++s) {
        if (sl[s] > 0.f) mmax = fmaxf(mmax, sm[s]);
    }
    float acc = 0.f, ltot = 0.f;
#pragma unroll
    for (int s = 0; s < NSPLITS; ++s) {
        if (sl[s] > 0.f) {
            const float w = ex2_approx(sm[s] - mmax);
            ltot += sl[s] * w;
            acc  = fmaf(tmp_o[(s * GQA + head) * D + d], w, acc);
        }
    }
    dst[head * D + d] = ltot > 0.f ? acc / ltot : 0.f;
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

static uint16_t host_f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (exp << 10) | ((mant + 0x1000u) >> 13));
}
static float host_f16_to_f32(uint16_t h) {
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
    const int n_kv = 8192, n_rows = 2112;
    printf("dev %d (%s, cc %d.%d) QSA sparse decode v2 D=256 GQA=8 n_kv=%d n_rows=%d (%.2f MB K+V)\n",
           dev, prop.name, prop.major, prop.minor, n_kv, n_rows, 2.0 * n_rows * D * 2 / 1e6);
    cudaStream_t st; CK(cudaStreamCreate(&st));
    std::vector<float> hQ(GQA * D);
    std::vector<uint16_t> hK((size_t) n_kv * D), hV((size_t) n_kv * D);
    std::vector<int32_t> hR(n_rows);
    srand(7);
    for (auto & v : hQ) v = (rand()%2001 - 1000) / 1000.f;
    for (auto & v : hK) v = host_f32_to_f16((rand()%2001 - 1000) / 1000.f);
    for (auto & v : hV) v = host_f32_to_f16((rand()%2001 - 1000) / 1000.f);
    for (int i = 0; i < n_rows; ++i) hR[i] = (i * 3 + 17) % n_kv;

    const float scale = 1.0f / sqrtf((float) D);
    std::vector<float> ref(GQA * D, 0.f);
    for (int h = 0; h < GQA; ++h) {
        std::vector<double> sc(n_rows);
        double mx = -1e30;
        for (int i = 0; i < n_rows; ++i) {
            double s = 0; int r = hR[i];
            for (int d = 0; d < D; ++d) s += (double) hQ[h*D + d] * host_f16_to_f32(hK[(size_t)r*D + d]);
            sc[i] = s * scale; if (sc[i] > mx) mx = sc[i];
        }
        double sum = 0;
        for (int i = 0; i < n_rows; ++i) { sc[i] = exp(sc[i] - mx); sum += sc[i]; }
        for (int d = 0; d < D; ++d) {
            double acc = 0;
            for (int i = 0; i < n_rows; ++i) acc += sc[i] * host_f16_to_f32(hV[(size_t)hR[i]*D + d]);
            ref[h*D + d] = (float)(acc / sum);
        }
    }

    float4 * dQ, * dTmpO; uint4 * dK, * dV; int32_t * dR; float2 * dTmpML; float * dDst;
    CK(cudaMalloc(&dQ, GQA * D * 4)); CK(cudaMalloc(&dK, (size_t)n_kv * D * 2)); CK(cudaMalloc(&dV, (size_t)n_kv * D * 2));
    CK(cudaMalloc(&dR, n_rows * 4)); CK(cudaMalloc(&dTmpO, 128 * GQA * D * 4)); CK(cudaMalloc(&dTmpML, 128 * GQA * 8));
    CK(cudaMalloc(&dDst, GQA * D * 4));
    CK(cudaMemcpy(dQ, hQ.data(), GQA*D*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dK, hK.data(), (size_t)n_kv*D*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV, hV.data(), (size_t)n_kv*D*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dR, hR.data(), n_rows*4, cudaMemcpyHostToDevice));

    auto bench = [&](auto tag_ns, auto tag_mb) {
        constexpr int NS = decltype(tag_ns)::value;
        constexpr int MB = decltype(tag_mb)::value;
        float us = tgraph(st, [&]{
            kepler_qsa_dec_split_v2<NS, MB><<<NS, dim3(32, 8), 0, st>>>(dQ, dK, dV, dR, n_rows, scale * LOG2E, dTmpO, dTmpML);
            kepler_qsa_dec_merge<NS><<<GQA, 256, 0, st>>>((const float *) dTmpO, dTmpML, dDst);
        });
        std::vector<float> out(GQA * D);
        CK(cudaMemcpy(out.data(), dDst, GQA*D*4, cudaMemcpyDeviceToHost));
        float me = 0.f; for (size_t i = 0; i < out.size(); ++i) me = fmaxf(me, fabsf(out[i] - ref[i]));
        printf("  NSPLITS=%2d MINB=%d: %6.2f us  (%.1f GB/s)  max_err=%.2e\n", NS, MB, us, (2.0*n_rows*D*2/1e9)/(us/1e6), me);
    };
    bench(std::integral_constant<int, 30>{}, std::integral_constant<int, 4>{});
    bench(std::integral_constant<int, 45>{}, std::integral_constant<int, 4>{});
    bench(std::integral_constant<int, 60>{}, std::integral_constant<int, 4>{});
    bench(std::integral_constant<int, 90>{}, std::integral_constant<int, 4>{});
    return 0;
}
