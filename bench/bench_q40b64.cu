// C2-K40: gate + up GLU of the MoE experts (K = 2048, 256 rows per card, 8 experts, NT tokens) with 4.25 bpw formats that are cheaper to
// decode on Kepler than IQ4_XS, with cold instruction caches (cold.cuh). Reference = the production kernels kx_glu<0,1,12> / <1,2,12>.
//   F 0: Q4_0 with a scale per 64 weights, block of 256 = 4 half scales + 128 bytes of nibbles (136 bytes, as IQ4_XS)
//   F 1: the same weights, scales of a row first (64 bytes), then 1024 bytes of nibbles: 16-byte loads
//   F 2: symmetric 8-entry table + sign (u = byte, value u - 127.5; the negative half is ~u), layout of F 1
// XF: FWHT-256 of x 0 = none (x comes transformed), 1 = in every block of the GLU kernel; k_fwht = one small launch per layer instead
// MIX: weights of 8 that are converted with I2F instead of PRMT
// Build: nvcc -O3 -DNDEBUG -use_fast_math -extended-lambda -std=c++17 -arch=sm_35 -I <tree>/ggml/{include,src,src/ggml-cuda} -I bench ...
#include "cold.cuh"
static constexpr int NE = 256, NU = 8, NL = 64, N = 256, NB = 8;
#define FB(t, k) __int_as_float(__byte_perm((t), 0x3F000000u, 0x7044u | ((k) << 8))) // 0.5 + byte k / 256

// x of 32 weights per lane, 8 lanes = one block of 256; natural order: index = 32*s + i
static __device__ __forceinline__ void fwht32(float * v) {
#pragma unroll
    for (int h = 1; h < 32; h <<= 1)
#pragma unroll
        for (int i = 0; i < 32; ++i) if (!(i & h)) { const float a = v[i], b = v[i + h]; v[i] = a + b; v[i + h] = a - b; }
}
template <int F, int RP, int XF, int MIX, int MINB>
static __global__ void __launch_bounds__(64, MINB) q_glu(const kg_args a) {
    constexpr int R = 2*RP;
    __shared__ float red[2][2][R];
    const int tid = threadIdx.x, lane = tid & 31, ib = tid >> 3, s = tid & 7;
    const char * W, * W2; const float * xb; float * y;
    if (!kg_channel(a, W, xb, y, &W2)) { for (int i = blockIdx.x*64 + tid; i < a.nrows; i += gridDim.x*64) y[i] = 0.0f; return; }
    float4 xv[8]; const float4 * xp = (const float4 *) (xb + ib*256 + 32*s);
#pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = __ldg(xp + i);
    if (XF) {
        float v[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[4*i] = xv[i].x; v[4*i + 1] = xv[i].y; v[4*i + 2] = xv[i].z; v[4*i + 3] = xv[i].w; }
        fwht32(v);
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) { const float sg = (lane & o) ? -1.0f : 1.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = fmaf(sg, v[i], __shfl_xor_sync(0xffffffff, v[i], o, 32)); }
#pragma unroll
        for (int i = 0; i < 8; ++i) { xv[i].x = v[4*i]*0.0625f; xv[i].y = v[4*i + 1]*0.0625f; xv[i].z = v[4*i + 2]*0.0625f; xv[i].w = v[4*i + 3]*0.0625f; }
    }
    // offset: PRMT weights (0.5 + zero/256), I2F weights zero/256 (scaled with 1/256 below)
    constexpr float Z = F == 2 ? 127.5f : 8.0f;
    float op = 0.0f, oi = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float e[4] = {xv[i].x, xv[i].y, xv[i].z, xv[i].w};
#pragma unroll
        for (int k = 0; k < 4; ++k) { if (F == 2 ? (i & 1)*4 + k >= 8 - MIX : k >= 4 - MIX/2) oi += e[k]; else op += e[k]; } }
    const float off = (128.0f + Z)*op + Z*oi;
    const uint32_t bo = F ? 64 + ib*128 + 16*s : ib*136 + 8 + 16*s, so = F ? ib*8 + 2*(s >> 1) : ib*136 + 2*(s >> 1);
    W += 0; int buf = 0;
    for (int row0 = blockIdx.x*RP; row0 < a.nrows; row0 += gridDim.x*RP) {
        uint4 q[R]; uint32_t sc[R]; float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const char * p = (r >= RP ? W2 : W) + (uint32_t) min(row0 + r % RP, a.nrows - 1)*(uint32_t) a.row_stride;
            if (F) q[r] = __ldg((const uint4 *) (p + bo));
            else { const uint2 c = __ldg((const uint2 *) (p + bo)), d = __ldg((const uint2 *) (p + bo) + 1); q[r] = make_uint4(c.x, c.y, d.x, d.y); }
            sc[r] = __ldcg((const unsigned short *) (p + so));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t qq[4] = {q[r].x, q[r].y, q[r].z, q[r].w}; float sp = 0.0f, si = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t t0, t1; const float4 A = xv[2*w], C = xv[2*w + 1];
                if (F < 2) { t0 = qq[w] & 0x0F0F0F0Fu; t1 = (qq[w] >> 4) & 0x0F0F0F0Fu; }
                else {
                    const uint32_t k = qq[w] & 0x77777777u, h = qq[w] << 4;
                    t0 = kx_prmt(0xAC9A8E84u, 0xFFE1CCBCu, k)       ^ kx_prmt(qq[w], h, 0x9D8Cu);
                    t1 = kx_prmt(0xAC9A8E84u, 0xFFE1CCBCu, k >> 16) ^ kx_prmt(qq[w], h, 0xBFAEu);
                }
#define TM(t, k, xx, idx) if ((F == 2 ? (idx) >= 8 - MIX : ((idx) & 3) >= 4 - MIX/2)) si = fmaf(kg_cvt_u8<k>(t), xx, si); else sp = fmaf(FB(t, k), xx, sp)
                TM(t0, 0, A.x, 0); TM(t0, 1, A.y, 1); TM(t0, 2, A.z, 2); TM(t0, 3, A.w, 3);
                TM(t1, 0, C.x, 4); TM(t1, 1, C.y, 5); TM(t1, 2, C.z, 6); TM(t1, 3, C.w, 7);
            }
            acc[r] = __half2float(__ushort_as_half((unsigned short) sc[r]))*(MIX ? fmaf(256.0f, sp, si - off) : fmaf(256.0f, sp, -off));
        }
        kx_reduce<R, 32>(acc, lane);
        if (lane % (32/R) == 0) red[buf][tid >> 5][lane/(32/R)] = acc[0];
        __syncthreads();
        if (tid < RP && row0 + tid < a.nrows)
            y[row0 + tid] = kg_swiglu(red[buf][0][RP + tid] + red[buf][1][RP + tid], red[buf][0][tid] + red[buf][1][tid]);
        buf ^= 1;
    }
}
// x of a token (2048) -> FWHT of its 8 blocks: one CUDA block per 256 values, 256 threads with shared memory
static __global__ void __launch_bounds__(64, 8) k_fwht(const float * x, float * y, const int64_t st) { // grid (8, NT); 4 values per thread
    __shared__ float sm[256];
    const int t = threadIdx.x; const float * p = x + blockIdx.y*st + blockIdx.x*256; float * o = y + blockIdx.y*st + blockIdx.x*256;
    const float4 q = __ldg((const float4 *) (p + 4*t)); float v[4] = {q.x, q.y, q.z, q.w};
    auto b4 = [&] { const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3]; v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d; };
    b4();
    int m = 1; // every pass: radix 4 over index bits (m, 2m) with a transpose: write thread-major, read value-major
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
#pragma unroll
        for (int i = 0; i < 4; ++i) sm[i*64 + t] = v[i];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sm[t*4 + i];
        __syncthreads();
        b4(); m <<= 2;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i*64 + t] = v[i]*0.0625f; // index bits are rotated by 6 here, this undoes it
}
static double dot_ref(const std::vector<uint8_t> & w, size_t esz, size_t rs, int F, int e, int r, const float * x) {
    static const int T[8] = {0x84, 0x8E, 0x9A, 0xAC, 0xBC, 0xCC, 0xE1, 0xFF};
    const uint8_t * p = w.data() + e*esz + r*rs; double sum = 0;
    for (int k = 0; k < 2048; ++k) {
        const int ib = k/256, j = k%256, s = j/32, i = j%32;
        const uint8_t * q = F ? p + 64 + ib*128 + 16*s : p + ib*136 + 8 + 16*s; const uint8_t * sp = F ? p + ib*8 + 2*(s/2) : p + ib*136 + 2*(s/2);
        const int by = (i/8)*4 + i%4, n = (i%8 < 4) ? q[by] & 15 : q[by] >> 4; double v;
        if (F < 2) v = n - 8;
        else { // nibbles in the order of the selector
            const uint8_t b = q[(i/8)*4 + (i%8)/2]; const int m = (i & 1) ? b >> 4 : b & 15; const int u = T[m & 7]; v = ((m & 8) ? 255 - u : u) - 127.5;
        }
        uint16_t h; memcpy(&h, sp, 2); const double d = (1.0 + (h & 1023)/1024.0)*std::pow(2.0, (double) (h >> 10) - 15.0); sum += d*v*x[k];
    }
    return sum;
}
int main() {
    int nd; CK(cudaGetDeviceCount(&nd));
    for (int dev = 0; dev < nd; ++dev) {
        CK(cudaSetDevice(dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev)); cold_t0 = 0; cold_init();
        printf("== dev %d %s\n", dev, pr.name); srand(1 + dev);
        std::vector<int> hid(NL*NU*3); for (auto & v : hid) v = rand() % NE;
        int * did; CK(cudaMalloc(&did, hid.size()*4)); CK(cudaMemcpy(did, hid.data(), hid.size()*4, cudaMemcpyHostToDevice));
        std::vector<float> hx(2048*3), wx(2048*3); for (auto & v : hx) v = rand()/(float) RAND_MAX - 0.5f;
        for (int b = 0; b < 24; ++b) { float * v = wx.data() + b*256; memcpy(v, hx.data() + b*256, 1024);
            for (int h = 1; h < 256; h <<= 1) for (int i = 0; i < 256; ++i) if (!(i & h)) { float p = v[i], q = v[i + h]; v[i] = p + q; v[i + h] = p - q; }
            for (int i = 0; i < 256; ++i) v[i] /= 16; }
        float * dx, * dw, * dy; CK(cudaMalloc(&dx, 1 << 16)); CK(cudaMalloc(&dw, 1 << 16)); CK(cudaMalloc(&dy, 1 << 20));
        CK(cudaMemcpy(dx, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
        k_fwht<<<dim3(8, 3), 64>>>(dx, dw, 2048); std::vector<float> o(2048*3); CK(cudaMemcpy(o.data(), dw, o.size()*4, cudaMemcpyDeviceToHost));
        double e1 = 0; for (int i = 0; i < 6144; ++i) e1 = fmax(e1, fabs(o[i] - wx[i])); printf("k_fwht max err %.1e \n", e1);
        const size_t nbytes = (size_t) NE*N*NB*144; // enough for all formats
        std::vector<uint8_t> h1(nbytes), h2(nbytes); for (auto & v : h1) v = rand(); for (auto & v : h2) v = rand();
        char * d1, * d2; CK(cudaMalloc(&d1, nbytes)); CK(cudaMalloc(&d2, nbytes));
        auto put = [&](int blk, int nsc, int stride_row) { // valid half scales, ~0.004
            for (auto * h : {&h1, &h2}) for (size_t p = 0; p + blk <= nbytes; p += stride_row) for (int i = 0; i < nsc; ++i) { (*h)[p + 2*i] = rand(); (*h)[p + 2*i + 1] = 0x1C + (rand() & 1); }
            CK(cudaMemcpy(d1, h1.data(), nbytes, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d2, h2.data(), nbytes, cudaMemcpyHostToDevice)); };
        for (int NT : {2, 3}) {
            kg_args a{}; a.W = d1; a.W2 = d2; a.x = dx; a.y = dy; a.nrows = N; a.nb = NB; a.n_used = NU; a.ne11 = 1; a.ids_s0 = 1; a.ids_s1 = NU;
            a.s_x_tok = 2048; a.s_y_slot = N; a.s_y_tok = N*NU; double t0 = 0;
            auto run = [&](const char * tag, int F, int bb, bool wh, auto launch) {
                a.row_stride = NB*bb; a.s_expert = (int64_t) N*NB*bb; kg_args b = a; b.ids = did; launch(b); double me = 0, mx = 0;
                if (F >= 0) { std::vector<float> y(N*NU*NT); CK(cudaMemcpy(y.data(), dy, y.size()*4, cudaMemcpyDeviceToHost));
                    for (int t = 0; t < NT; ++t) for (int s = 0; s < NU; s += 3) for (int r = 0; r < N; r += 17) { const int e = hid[t*NU + s]; const float * x = (wh ? wx : hx).data() + t*2048;
                        const double u = dot_ref(h1, a.s_expert, a.row_stride, F, e, r, x), g = dot_ref(h2, a.s_expert, a.row_stride, F, e, r, x), v = g/(1 + exp(-g))*u;
                        me = fmax(me, fabs(v - y[t*N*NU + s*N + r])); mx = fmax(mx, fabs(v)); } }
                const double t = cold_time([&](int i) { kg_args c = a; c.ids = did + (i % NL)*NU*3; launch(c); }); if (t0 == 0) t0 = t;
                printf("NT %d %-34s %7.2f us  %+6.2f", NT, tag, t, t - t0); if (F >= 0) printf("  err %.1e of %.1e", me, mx); printf("\n"); fflush(stdout); };
            const dim3 g(64, NU*NT), g2(32, NU*NT);
            put(136, 1, 136); run("IQ4_XS prod kx_glu<0,1,12>", -1, 136, false, [&](const kg_args & c) { kx_glu<0, 1, 12><<<g, 64>>>(c); });
            put(144, 2, 144); run("Q4_K   prod kx_glu<1,2,12>", -1, 144, false, [&](const kg_args & c) { kx_glu<1, 2, 12><<<g, 64>>>(c); });
#define V(F, RP, XF, MIX, MB, G) run("q_glu F" #F " RP" #RP " XF" #XF " MIX" #MIX " MB" #MB " " #G, F, 136, XF, [&](const kg_args & c) { q_glu<F, RP, XF, MIX, MB><<<G, 64>>>(c); })
#define VW(F, RP, MIX, MB, G) run("k_fwht + F" #F " RP" #RP " MIX" #MIX " MB" #MB " " #G, F, 136, true, [&](const kg_args & c) { k_fwht<<<dim3(8, NT), 64>>>(dx, dw, 2048); kg_args d = c; d.x = dw; q_glu<F, RP, 0, MIX, MB><<<G, 64>>>(d); })
            put(136, 4, 136); V(0, 2, 0, 4, 12, g);
            put(1088, 32, 1088);
            V(1, 1, 0, 4, 12, g); V(1, 2, 0, 2, 12, g); V(1, 2, 0, 4, 12, g); V(1, 2, 0, 4, 16, g); V(1, 2, 0, 4, 10, g); V(1, 2, 0, 4, 12, g2); V(1, 2, 0, 6, 12, g);
            VW(1, 2, 4, 12, g); V(1, 2, 1, 4, 12, g); V(1, 2, 1, 4, 12, g2);
            V(2, 1, 0, 4, 12, g); V(2, 2, 0, 4, 12, g); V(2, 2, 0, 3, 12, g); V(2, 2, 0, 4, 16, g);
            const double tf = cold_time([&](int) { k_fwht<<<dim3(8, NT), 64>>>(dx, dw, 2048); }); printf("NT %d k_fwht alone (cold) %33.2f us\n", NT, tf);
        }
    }
}
