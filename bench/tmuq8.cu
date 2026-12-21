// Checks two claims of the 2026-12-21 research PDF on the K40s:
// (1) BC4 (SignedBlockCompressed4) textures are usable through the CUDA API on driver 470;
// (2) int8 weights through the TMU (tex1Dfetch<float4>, cudaReadModeNormalizedFloat) are exact (c/127) and
//     make a dense GEMV faster than __ldg + the 0x4B000000 decode (0064), NC=1 and NC=2, x staged in smem.
// Build: nvcc -O3 -arch=sm_35 -o tmuq8 tmuq8.cu   Run: ./tmuq8 [device]
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s -> %s\n", #x, cudaGetErrorString(e_)); } } while (0)

constexpr int K = 2048, ROWS = 6144, NB = K / 32; // q8_0-like: one f32 scale per 32 weights (synthetic layout)

__device__ __forceinline__ void dec4(uint32_t w, float & a, float & b, float & c, float & d) {
    const uint32_t u = w ^ 0x80808080u;
    a = __uint_as_float(0x4B000000u | __byte_perm(u, 0, 0x4440)) - 8388736.0f;
    b = __uint_as_float(0x4B000000u | __byte_perm(u, 0, 0x4441)) - 8388736.0f;
    c = __uint_as_float(0x4B000000u | __byte_perm(u, 0, 0x4442)) - 8388736.0f;
    d = __uint_as_float(0x4B000000u | __byte_perm(u, 0, 0x4443)) - 8388736.0f;
}

// one warp per row, lane l takes blocks l and l+32 (32 weights each); x[NC][K] in smem
template <int NC, bool TEX>
__global__ void __launch_bounds__(128, 8) gemv(const int8_t * W, cudaTextureObject_t T, const float * S,
                                               const float * X, float * Y) {
    __shared__ float4 xs[NC][K / 4];
    for (int i = threadIdx.x; i < NC * K / 4; i += blockDim.x) xs[i / (K / 4)][i % (K / 4)] = ((const float4 *) X)[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    float acc[NC] = {};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int b = lane + 32 * h;
        float s = __ldg(S + (size_t) row * NB + b);
        if (TEX) s *= 127.0f;
        float p[NC] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float f0, f1, f2, f3;
            if (TEX) {
                const float4 t = tex1Dfetch<float4>(T, (int) (((size_t) row * K + b * 32) / 4 + j));
                f0 = t.x; f1 = t.y; f2 = t.z; f3 = t.w;
            } else {
                const uint32_t w = __ldg((const uint32_t *) (W + (size_t) row * K + b * 32) + j);
                dec4(w, f0, f1, f2, f3);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = xs[c][b * 8 + j];
                p[c] = fmaf(f0, xv.x, p[c]); p[c] = fmaf(f1, xv.y, p[c]);
                p[c] = fmaf(f2, xv.z, p[c]); p[c] = fmaf(f3, xv.w, p[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = fmaf(s, p[c], acc[c]);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o);
        if (lane == 0) Y[c * ROWS + row] = v;
    }
}

__global__ void norm_probe(cudaTextureObject_t T, float4 * out) { out[threadIdx.x] = tex1Dfetch<float4>(T, threadIdx.x); }

template <int NC, bool TEX>
static float run(const int8_t * W, cudaTextureObject_t T, const float * S, const float * X, float * Y) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) gemv<NC, TEX><<<ROWS / 4, 128>>>(W, T, S, X, Y);
    cudaEventRecord(a);
    const int it = 200;
    for (int i = 0; i < it; ++i) gemv<NC, TEX><<<ROWS / 4, 128>>>(W, T, S, X, Y);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    return 1000.0f * ms / it;
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp p; cudaGetDeviceProperties(&p, dev);
    int drv = 0, rt = 0; cudaDriverGetVersion(&drv); cudaRuntimeGetVersion(&rt);
    printf("device %d %s cc %d.%d, driver API %d, runtime %d\n", dev, p.name, p.major, p.minor, drv, rt);

    // (1) BC4 array
    {
        cudaChannelFormatDesc d = cudaCreateChannelDesc<void>();
        d = cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKindSignedBlockCompressed4);
        cudaArray_t arr = nullptr;
        cudaError_t e = cudaMallocArray(&arr, &d, 256, 256);
        printf("BC4 cudaMallocArray: %s\n", cudaGetErrorString(e));
        cudaGetLastError();
        if (arr) cudaFreeArray(arr);
    }

    // (2a) exactness of the normalized char4 read for all 256 byte values
    std::vector<int8_t> v(1024);
    for (int i = 0; i < 1024; ++i) v[i] = (int8_t) (i & 0xff);
    int8_t * dv; CK(cudaMalloc(&dv, 1024)); CK(cudaMemcpy(dv, v.data(), 1024, cudaMemcpyHostToDevice));
    auto mktex = [](const void * ptr, size_t bytes) {
        cudaResourceDesc rd = {}; rd.resType = cudaResourceTypeLinear; rd.res.linear.devPtr = (void *) ptr;
        rd.res.linear.desc = cudaCreateChannelDesc<char4>(); rd.res.linear.sizeInBytes = bytes;
        cudaTextureDesc td = {}; td.readMode = cudaReadModeNormalizedFloat;
        cudaTextureObject_t t = 0; CK(cudaCreateTextureObject(&t, &rd, &td, nullptr)); return t;
    };
    {
        cudaTextureObject_t t = mktex(dv, 1024);
        float4 * dout; CK(cudaMalloc(&dout, 256 * sizeof(float4)));
        norm_probe<<<1, 256>>>(t, dout);
        std::vector<float> o(1024); CK(cudaMemcpy(o.data(), dout, 4096, cudaMemcpyDeviceToHost));
        int ne_div = 0, ne_back = 0;
        for (int i = 0; i < 256; ++i) {
            const int c = (int8_t) i; const float f = o[i];
            const float ref = c == -128 ? -1.0f : (float) c / 127.0f;
            if (f != ref) ++ne_div;
            if (c != -128 && f * 127.0f != (float) c) ++ne_back;
        }
        printf("normalized char: f != c/127 for %d of 256, f*127 != c for %d of 255 (c=-128 -> %g)\n", ne_div, ne_back, o[128]);
        cudaDestroyTextureObject(t); cudaFree(dout);
    }

    // (2b) GEMV timing + result comparison
    std::vector<int8_t> w((size_t) ROWS * K); std::vector<float> s((size_t) ROWS * NB), x(4 * K);
    srand(1);
    for (auto & e : w) { int q = rand() % 255 - 127; e = (int8_t) q; } // q8_0 range, no -128
    for (auto & e : s) e = 1e-3f * (1 + rand() % 100);
    for (auto & e : x) e = (rand() % 2001 - 1000) * 1e-3f;
    int8_t * dW; float * dS, * dX, * dY; CK(cudaMalloc(&dW, w.size())); CK(cudaMalloc(&dS, s.size() * 4));
    CK(cudaMalloc(&dX, x.size() * 4)); CK(cudaMalloc(&dY, 4 * ROWS * 4));
    CK(cudaMemcpy(dW, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dS, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dX, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    cudaTextureObject_t T = mktex(dW, w.size());
    std::vector<float> y0(2 * ROWS), y1(2 * ROWS);
    gemv<2, false><<<ROWS / 4, 128>>>(dW, T, dS, dX, dY); CK(cudaMemcpy(y0.data(), dY, 2 * ROWS * 4, cudaMemcpyDeviceToHost));
    gemv<2, true><<<ROWS / 4, 128>>>(dW, T, dS, dX, dY);  CK(cudaMemcpy(y1.data(), dY, 2 * ROWS * 4, cudaMemcpyDeviceToHost));
    int ndiff = 0; double maxrel = 0;
    for (int i = 0; i < 2 * ROWS; ++i) if (y0[i] != y1[i]) { ++ndiff; maxrel = fmax(maxrel, fabs(y0[i] - y1[i]) / (fabs(y0[i]) + 1e-20)); }
    printf("GEMV ldg vs tex: %d of %d outputs differ, max rel diff %.3g\n", ndiff, 2 * ROWS, maxrel);
    const double mb = (double) ROWS * K * (1 + 4.0 / 32) / 1e6; // int8 + f32 scale per 32
    float t;
    t = run<1, false>(dW, T, dS, dX, dY); printf("NC=1 ldg+0x4B  %7.1f us %6.1f GB/s\n", t, mb / t * 1e3 / 1e3);
    t = run<1, true >(dW, T, dS, dX, dY); printf("NC=1 tex norm  %7.1f us %6.1f GB/s\n", t, mb / t * 1e3 / 1e3);
    t = run<2, false>(dW, T, dS, dX, dY); printf("NC=2 ldg+0x4B  %7.1f us %6.1f GB/s\n", t, mb / t * 1e3 / 1e3);
    t = run<2, true >(dW, T, dS, dX, dY); printf("NC=2 tex norm  %7.1f us %6.1f GB/s\n", t, mb / t * 1e3 / 1e3);
    t = run<4, false>(dW, T, dS, dX, dY); printf("NC=4 ldg+0x4B  %7.1f us %6.1f GB/s\n", t, mb / t * 1e3 / 1e3);
    t = run<4, true >(dW, T, dS, dX, dY); printf("NC=4 tex norm  %7.1f us %6.1f GB/s\n", t, mb / t * 1e3 / 1e3);
    return 0;
}
