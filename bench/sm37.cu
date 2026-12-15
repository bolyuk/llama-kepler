// Empirical per-SM resources: are 2 blocks of 40 KB smem / 64K regs co-resident on one SM?
#include <cstdio>
#include <cuda_runtime.h>
__global__ void spin_smem(long long cyc, float *out){
  extern __shared__ float sm[]; sm[threadIdx.x] = threadIdx.x; __syncthreads();
  long long t0 = clock64(); while (clock64() - t0 < cyc) {}
  if (threadIdx.x == 0) out[blockIdx.x] = sm[5];
}
__global__ void __launch_bounds__(1024,1) spin_regs(long long cyc, float *out){
  float v[56];
#pragma unroll
  for (int i = 0; i < 56; i++) v[i] = threadIdx.x * (i + 1);
  long long t0 = clock64();
  while (clock64() - t0 < cyc) {
#pragma unroll
    for (int i = 0; i < 56; i++) v[i] = v[i] * 1.0001f + v[(i + 7) % 56];
  }
  float s = 0;
#pragma unroll
  for (int i = 0; i < 56; i++) s += v[i];
  out[blockIdx.x * 1024 + threadIdx.x] = s;
}
template <class F> float timeit(F f){
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  f(); cudaDeviceSynchronize(); cudaEventRecord(a); f(); cudaEventRecord(b); cudaEventSynchronize(b);
  float ms; cudaEventElapsedTime(&ms, a, b); return ms;
}
int main(){
  int n; cudaGetDeviceCount(&n);
  cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, spin_regs);
  printf("spin_regs: %d regs/thread -> %d regs/block\n", fa.numRegs, fa.numRegs * 1024);
  for (int d = 0; d < n; d++) {
    cudaSetDevice(d); cudaDeviceProp p; cudaGetDeviceProperties(&p, d);
    float *o; cudaMalloc(&o, 64 * 1024 * 4 * 4); int sms = p.multiProcessorCount;
    long long cyc = 200000000LL; // ~0.23 s at 875 MHz
    printf("dev%d %s cc%d.%d\n", d, p.name, p.major, p.minor);
    for (int k = 1; k <= 3; k++) {
      float t = timeit([&]{ spin_smem<<<sms * k, 128, 40 * 1024>>>(cyc, o); });
      printf("  smem 40KB/block, %d blocks/SM: %.0f ms\n", k, t);
    }
    for (int k = 1; k <= 2; k++) {
      float t = timeit([&]{ spin_regs<<<sms * k, 1024>>>(cyc / 20, o); });
      printf("  regs %d/block,   %d blocks/SM: %.0f ms  (%s)\n", fa.numRegs * 1024, k, t, cudaGetErrorString(cudaGetLastError()));
    }
  }
}
