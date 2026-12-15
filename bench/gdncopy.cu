// Floor for the GDN one-token step: read 2 MB state + write 2 MB, same CTA shape (H=32 x 8 CTAs of 4 warps, 16 floats/lane)
#include <cstdio>
#include <cuda_runtime.h>
template <int WARPS, int CPT> __global__ void __launch_bounds__(32*WARPS) cp(const float4 * __restrict__ in, float4 * __restrict__ out) {
  const size_t base = ((size_t) blockIdx.x * WARPS + threadIdx.y) * 32 * 4 * CPT + threadIdx.x;
  float4 v[4*CPT];
#pragma unroll
  for (int r = 0; r < 4*CPT; r++) v[r] = in[base + 32*r];
#pragma unroll
  for (int r = 0; r < 4*CPT; r++) { v[r].x *= 0.99f; out[base + 32*r] = v[r]; }
}
template <int WARPS, int CPT> void run(const float4 * in, float4 * out, cudaStream_t s) {
  const int n4 = 32*128*128/4, blocks = n4 / (32*4*CPT*WARPS);
  cudaGraph_t g; cudaGraphExec_t ge;
  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  for (int i = 0; i < 100; i++) cp<WARPS, CPT><<<blocks, dim3(32, WARPS), 0, s>>>(in, out);
  cudaStreamEndCapture(s, &g); cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
  cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  cudaEventRecord(a, s); cudaGraphLaunch(ge, s); cudaEventRecord(b, s); cudaEventSynchronize(b);
  float ms; cudaEventElapsedTime(&ms, a, b);
  printf("  warps %d, float4/lane %2d, %4d CTAs: %6.1f us (%3.0f GB/s)\n", WARPS, 4*CPT, blocks, ms*10, 4.0*1048576/(ms*10)/1e3);
}
int main() {
  int n; cudaGetDeviceCount(&n);
  for (int d = 0; d < n; d++) {
    cudaSetDevice(d); cudaDeviceProp p; cudaGetDeviceProperties(&p, d); printf("%s\n", p.name);
    float4 *in, *out; cudaMalloc(&in, 2 << 20); cudaMalloc(&out, 2 << 20); cudaMemset(in, 0, 2 << 20);
    cudaStream_t s; cudaStreamCreate(&s);
    run<4, 1>(in, out, s); run<2, 1>(in, out, s); run<1, 1>(in, out, s); run<4, 2>(in, out, s); run<8, 1>(in, out, s);
  }
}
