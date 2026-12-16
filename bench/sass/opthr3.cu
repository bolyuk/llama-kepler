// RESEARCH J, take 2: inline PTX so nothing folds; check SASS for the instruction counts.
#include <cstdio>
#include <cuda_runtime.h>
#define XOR(d, s) asm volatile("xor.b32 %0, %0, %1;" : "+r"(d) : "r"(s))
#define AND(d, s) asm volatile("and.b32 %0, %0, %1;" : "+r"(d) : "r"(s))
#define OR(d, s)  asm volatile("or.b32 %0, %0, %1;"  : "+r"(d) : "r"(s))
#define ADD(d, s) asm volatile("add.u32 %0, %0, %1;" : "+r"(d) : "r"(s))
#define PRMT(d, s) asm volatile("prmt.b32 %0, %0, %1, 0x5140;" : "+r"(d) : "r"(s))
#define SHR(d)    asm volatile("shr.u32 %0, %0, 1;" : "+r"(d))
#define FMA(d, s) asm volatile("fma.rn.f32 %0, %0, %1, %1;" : "+f"(d) : "f"(s))
template <int OP> __global__ void k(unsigned *out, unsigned seed, int iters) {
  const int N = 8;
  unsigned a[N], b[N], c[N]; float f[N], g[N];
#pragma unroll
  for (int i = 0; i < N; i++) { a[i] = seed * (threadIdx.x + i + 1); b[i] = a[i] * 7u + 3u; c[i] = ~b[i] | 1u; f[i] = (float)a[i] * 1e-9f; g[i] = 0.99f + i * 1e-4f; }
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int i = 0; i < N; i++) {
      if (OP == 0) { XOR(a[i], b[i]); AND(a[i], c[i]); OR(a[i], b[i]); XOR(a[i], c[i]); }        // 4 LOP, 1 chain/i
      if (OP == 1) { XOR(a[i], b[i]); OR(c[i], a[(i+4)%N]); AND(b[i], c[(i+1)%N]); XOR(a[i], b[(i+2)%N]); } // 4 LOP, mixed chains
      if (OP == 2) { ADD(a[i], b[i]); ADD(a[i], c[i]); ADD(a[i], b[i]); ADD(a[i], c[i]); }
      if (OP == 3) { PRMT(a[i], b[i]); PRMT(a[i], c[i]); PRMT(a[i], b[i]); PRMT(a[i], c[i]); }
      if (OP == 4) { SHR(a[i]); SHR(b[i]); SHR(c[i]); SHR(a[i]); }
      if (OP == 5) { FMA(f[i], g[i]); FMA(f[i], g[i]); FMA(f[i], g[i]); FMA(f[i], g[i]); }
      if (OP == 6) { XOR(a[i], b[i]); FMA(f[i], g[i]); AND(a[i], c[i]); FMA(f[i], g[i]); }        // 2 LOP + 2 FMA
      if (OP == 7) { PRMT(a[i], b[i]); FMA(f[i], g[i]); PRMT(a[i], c[i]); FMA(f[i], g[i]); }      // 2 PRMT + 2 FMA
      if (OP == 8) { XOR(a[i], b[i]); FMA(f[i], g[i]); FMA(f[i], g[i]); FMA(f[i], g[i]); }        // 1 LOP + 3 FMA
    }
  }
  unsigned s = 0;
#pragma unroll
  for (int i = 0; i < N; i++) s += a[i] + b[i] + c[i] + __float_as_uint(f[i]);
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
template <int OP> void run(const char *nm, int sms) {
  unsigned *o; cudaMalloc(&o, 4 << 22); const int it = 4000, blocks = sms * 8, thr = 256;
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  k<OP><<<blocks, thr>>>(o, 0x9E3779B9u, 10); cudaEventRecord(a);
  k<OP><<<blocks, thr>>>(o, 0x9E3779B9u, it); cudaEventRecord(b); cudaEventSynchronize(b);
  float ms; cudaEventElapsedTime(&ms, a, b);
  double ins = (double)blocks * thr * it * 8 * 4;
  printf("  %-26s %6.1f ops/clk/SM  (%.2f warp-inst/clk)\n", nm, ins / (ms * 1e-3) / 875e6 / sms, ins / 32 / (ms * 1e-3) / 875e6 / sms);
  cudaFree(o);
}
int main() {
  int n; cudaGetDeviceCount(&n);
  for (int d = 0; d < n; d++) {
    cudaSetDevice(d); cudaDeviceProp p; cudaGetDeviceProperties(&p, d); printf("dev%d %s cc%d.%d\n", d, p.name, p.major, p.minor);
    int s = p.multiProcessorCount;
    run<0>("LOP 1 chain/i", s); run<1>("LOP mixed chains", s); run<2>("IADD", s); run<3>("PRMT", s);
    run<4>("SHR", s); run<5>("FFMA", s); run<6>("2 LOP + 2 FFMA", s); run<7>("2 PRMT + 2 FFMA", s); run<8>("1 LOP + 3 FFMA", s);
  }
}
