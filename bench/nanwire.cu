// does a NaN survive the int16 wire format of the AllReduce? pack as in allreduce.cu (0104), decode, compare
#include <cmath>
#include <cstdio>
#include <vector>
#define __shfl_xor_sync(m, v, o) __shfl_xor(v, o)
#define __ballot_sync(m, p) __ballot(p)
#define KG_AR_BFP_BLOCK 32
template <typename T>
static __global__ void kg_ar_bfp_pack_kernel(const float * __restrict__ src, T * __restrict__ q, float * __restrict__ scale, int n_wblocks) {
    constexpr int qmax = sizeof(T) == 1 ? 127 : 32767;
    const int lane = threadIdx.x & 31;
    for (int b = blockIdx.x*(blockDim.x/32) + threadIdx.x/32; b < n_wblocks; b += gridDim.x*(blockDim.x/32)) {
        const float x = src[b*KG_AR_BFP_BLOCK + lane];
        float m = fabsf(x);
        for (int o = 16; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        }
        const float inv = m > 0.0f ? (float) qmax/m : 0.0f;
        if (__ballot_sync(0xffffffffu, (__float_as_uint(x) & 0x7fffffffu) > 0x7f800000u) != 0) { // no x != x: the build uses fast math
            m = NAN; // fmaxf skips NaN and the integers cannot hold it: without this a NaN would silently become 0
        }
        q[b*KG_AR_BFP_BLOCK + lane] = (T) max(-qmax, min(qmax, __float2int_rn(x*inv)));
        if (lane == 0) {
            scale[b] = m*(1.0f/(float) qmax);
        }
    }
}


int main() {
    const int n = 1 << 16; std::vector<float> h(n); for (int i = 0; i < n; ++i) h[i] = sinf(i)*3; h[5000] = NAN; h[9000] = INFINITY; h[9001] = NAN;
    float * s, * k; short * q; cudaMalloc(&s, n*4); cudaMalloc(&k, n/8); cudaMalloc(&q, n*2); cudaMemcpy(s, h.data(), n*4, cudaMemcpyHostToDevice);
    kg_ar_bfp_pack_kernel<short><<<64, 256>>>(s, q, k, n/32);
    std::vector<short> hq(n); std::vector<float> hk(n/32); cudaMemcpy(hq.data(), q, n*2, cudaMemcpyDeviceToHost); cudaMemcpy(hk.data(), k, n/8, cudaMemcpyDeviceToHost);
    int bad = 0; double er = 0; for (int i = 0; i < n; ++i) { const float v = hq[i]*hk[i/32]; const bool nb = i/32 == 5000/32 || i/32 == 9000/32; if (std::isnan(v) != nb) ++bad; if (!nb) er = std::fmax(er, fabsf(v - h[i])); }
    printf("blocks with NaN wrong: %d, max error elsewhere %.1e, %s\n", bad, er, cudaGetErrorString(cudaGetLastError()));
}
