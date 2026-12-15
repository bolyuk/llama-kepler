// Per-SM issue throughput of PRMT / LOP / SHR / FFMA / denormal FFMA on Kepler
#include <cstdio>
#include <cuda_runtime.h>
#define N 8
template <int OP> __global__ void k(unsigned * out, unsigned seed, int iters) {
  unsigned a[N]; float f[N];
  for (int i = 0; i < N; i++) { a[i] = seed * (threadIdx.x + i + 1); f[i] = (float) a[i] * 1e-9f; }
  const unsigned sel = seed & 0x3333;
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int i = 0; i < N; i++) {
      if (OP == 0) a[i] = __byte_perm(a[i], a[(i+1)%N], sel);
      if (OP == 1) a[i] = (a[i] & 0x0F0F0F0Fu) ^ a[(i+1)%N];
      if (OP == 2) a[i] = (a[i] >> 3) + a[(i+1)%N];
      if (OP == 3) f[i] = fmaf(f[i], 1.0001f, f[(i+1)%N]);
      if (OP == 4) f[i] = fmaf(__int_as_float(a[i] & 0x000F0000u), 3.0f, f[i]);  // denormal operand
    }
  }
  unsigned s = 0; for (int i = 0; i < N; i++) s += a[i] + __float_as_uint(f[i]);
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
template <int OP> void run(const char * nm, int sms) {
  unsigned * o; cudaMalloc(&o, 4 << 22); const int it = 20000, blocks = sms * 8, thr = 256;
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  k<OP><<<blocks, thr>>>(o, 0x9E3779B9u, 10); cudaEventRecord(a);
  k<OP><<<blocks, thr>>>(o, 0x9E3779B9u, it); cudaEventRecord(b); cudaEventSynchronize(b);
  float ms; cudaEventElapsedTime(&ms, a, b);
  double ops = (double) blocks * thr * it * N * (OP == 1 || OP == 2 || OP == 4 ? 2 : 1);
  printf("  %-26s %6.1f ops/clk/SM\n", nm, ops / (ms * 1e-3) / 875e6 / sms);
  cudaFree(o);
}
int main() {
  int n; cudaGetDeviceCount(&n);
  for (int d = 0; d < n; d++) {
    cudaSetDevice(d); cudaDeviceProp p; cudaGetDeviceProperties(&p, d); printf("dev%d %s\n", d, p.name);
    run<0>("PRMT", p.multiProcessorCount);
    run<1>("LOP+LOP (AND,XOR)", p.multiProcessorCount);
    run<2>("SHR+IADD", p.multiProcessorCount);
    run<3>("FFMA", p.multiProcessorCount);
    run<4>("LOP+FFMA(denormal)", p.multiProcessorCount);
  }
}
