// Throughput (elements/clk/SM) of decode primitives, independent streams. Each element: XOR (fresh input) + conv + FADD/FFMA.
#include <cstdio>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define N 16
template <int OP> __global__ void k(unsigned * out, unsigned seed, int iters) {
  unsigned a[N]; float f[N];
  for (int i = 0; i < N; i++) { a[i] = seed * (threadIdx.x + i + 1); f[i] = 0.f; }
  for (int it = 0; it < iters; it++) {
    const unsigned u = it * 0x9E3779B9u;
#pragma unroll
    for (int i = 0; i < N; i++) {
      const unsigned v = a[i] ^ u;
      if (OP == 0) f[i] += __int_as_float(v);                                            // baseline XOR+FADD
      if (OP == 1) f[i] += __half2float(__ushort_as_half((unsigned short) v));           // F2F f16->f32
      if (OP == 2) f[i] += __uint2float_rn(v & 0xFF);                                    // I2F
      if (OP == 3) f[i] += __int_as_float(__byte_perm(v, 0x4B000000u, 0x7650));          // PRMT magic byte->float
      if (OP == 4) f[i] = fmaf(__int_as_float(v & 0x000F0000u), 3.f, f[i]);              // LOP + FFMA (ftz: denormal flushed)
      if (OP == 5) asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(f[i]) : "f"(__int_as_float(v & 0x000F0000u)), "f"(3.f)); // LOP + FFMA no-ftz
      if (OP == 6) f[i] += __int_as_float(((v & 0x7FFFu) << 13)) * 5.192297e33f;        // f16->f32 via SHL+LOP+FMUL
    }
  }
  float s = 0; for (int i = 0; i < N; i++) s += f[i];
  out[blockIdx.x * blockDim.x + threadIdx.x] = __float_as_uint(s);
}
template <int OP> void run(const char * nm, int sms) {
  unsigned * o; cudaMalloc(&o, 4 << 22); const int it = 4000, blocks = sms * 8, thr = 256;
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  k<OP><<<blocks, thr>>>(o, 0x9E3779B9u, 10); cudaEventRecord(a);
  k<OP><<<blocks, thr>>>(o, 0x9E3779B9u, it); cudaEventRecord(b); cudaEventSynchronize(b);
  float ms; cudaEventElapsedTime(&ms, a, b);
  printf("  %-34s %6.1f elem/clk/SM\n", nm, (double) blocks * thr * it * N / (ms * 1e-3) / 875e6 / sms);
  cudaFree(o);
}
int main() {
  cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); int sm = p.multiProcessorCount; printf("%s\n", p.name);
  run<0>("XOR+FADD (baseline)", sm); run<1>("XOR+F2F.F32.F16+FADD", sm); run<2>("XOR+LOP+I2F+FADD", sm);
  run<3>("XOR+PRMT+FADD", sm); run<4>("XOR+LOP+FFMA(ftz)", sm); run<5>("XOR+LOP+FFMA(no ftz, denormal)", sm);
  run<6>("XOR+LOP+SHL+FMUL+FADD (f16 magic)", sm);
}
