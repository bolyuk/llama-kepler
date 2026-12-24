#include <cstdint>
#define CV(ty, sh) __device__ __forceinline__ float
template <int K> __device__ __forceinline__ float a_u8(uint32_t w) { float f; asm("{ .reg .u32 t; shr.u32 t, %1, %2; cvt.rn.f32.u8 %0, t; }" : "=f"(f) : "r"(w), "n"(8*K)); return f; }
template <int K> __device__ __forceinline__ float a_s8(uint32_t w) { float f; asm("{ .reg .u32 t; shr.u32 t, %1, %2; cvt.rn.f32.s8 %0, t; }" : "=f"(f) : "r"(w), "n"(8*K)); return f; }
template <int K> __device__ __forceinline__ float a_u16(uint32_t w) { float f; asm("{ .reg .u16 t; .reg .u32 q; shr.u32 q, %1, %2; cvt.u16.u32 t, q; cvt.rn.f32.u8 %0, t; }" : "=f"(f) : "r"(w), "n"(8*K)); return f; }
template <int K> __device__ __forceinline__ float a_bfe(uint32_t w) { float f; asm("{ .reg .u32 t; bfe.u32 t, %1, %2, 8; cvt.rn.f32.u32 %0, t; }" : "=f"(f) : "r"(w), "n"(8*K)); return f; }
template <int K> __device__ __forceinline__ float a_vec(uint32_t w) { uchar4 c = *(uchar4 *) &w; return (float) (K == 0 ? c.x : K == 1 ? c.y : K == 2 ? c.z : c.w); }
template <int K> __device__ __forceinline__ float a_i8(uint32_t w) { return (float) (int8_t) (w >> (8*K)); }
#define KER(n, F) extern "C" __global__ void n(const uint32_t * p, float * o) { const uint32_t w = p[threadIdx.x]; const float4 x = ((const float4 *) p)[threadIdx.x + 9]; o[threadIdx.x] = F<0>(w)*x.x + F<1>(w)*x.y + F<2>(w)*x.z + F<3>(w)*x.w; }
KER(k_u8, a_u8) KER(k_s8, a_s8) KER(k_u16, a_u16) KER(k_bfe, a_bfe) KER(k_vec, a_vec) KER(k_i8, a_i8)
