#include <cstdio>
#include <cstdint>
// 8 independent chains per thread, 1024 iterations, count ops/clk/SM
template <int OP> __global__ void k(uint32_t * out, uint32_t s) {
    uint32_t v[8]; float f[8];
    for (int i = 0; i < 8; ++i) { v[i] = s + threadIdx.x*8 + i; f[i] = (float) v[i]; }
    for (int it = 0; it < 1024; ++it) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (OP == 0) v[i] = __byte_perm(v[i], 0x3F000000u, 0x7404u | ((i&3) << 4));
            if (OP == 1) v[i] = (v[i] & 0x00FF00FFu) | 0x4B000000u;   // 2 LOP
            if (OP == 2) v[i] = v[i] >> (i+1);
            if (OP == 3) f[i] = (float) (int8_t) (v[i] >> 8*(i&3)), v[i] += 1;
            if (OP == 4) f[i] = fmaf(f[i], 1.0001f, 0.5f);
            if (OP == 5) v[i] = v[i] + 0x01010101u;
        }
    }
    uint32_t r = 0; for (int i = 0; i < 8; ++i) r ^= v[i] ^ __float_as_uint(f[i]);
    if (r == 0x1234567u) out[0] = r;
}
template <int OP> void run(const char * n, int ops_per) {
    uint32_t * o; cudaMalloc(&o, 4);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    k<OP><<<15*16, 256>>>(o, 1);
    cudaEventRecord(a); k<OP><<<15*64, 256>>>(o, 1); cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    double ops = 15.0*64*256*1024*8*ops_per;
    printf("%-28s %6.1f ops/clk/SMX\n", n, ops / (ms*1e-3) / 875e6 / 15);
}
int main() {
    run<0>("PRMT", 1); run<1>("LOP x2 (counted 2)", 2); run<2>("SHR", 1); run<3>("I2F.S8+shift+IADD (counted 1)", 1);
    run<4>("FFMA", 1); run<5>("IADD", 1);
}
