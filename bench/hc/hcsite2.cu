// hc_down_inject + scale + silu + hc_up + HC_PRE on two cards: production pair of kernels (all work on both cards) vs one kernel,
// mirrored, vs one kernel per card doing half of the rows of each matrix with the exchanges through host memory inside.
// Every site is preceded by a 4096-float AllReduce kernel, as in the graph. NC = 2 tokens.
#include "cold.cuh"
#include "dsv4-hc.cu"
#include <cstring>
static const int MAXN = 4096;
static const size_t SLOT = MAXN*4 + 512;
static __device__ __forceinline__ float4 ld_cv(const float4 * p) { float4 r; asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w) : "l"(p)); return r; }
static __device__ __forceinline__ float ld_cv1(const float * p) { float r; asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(r) : "l"(p)); return r; }
static __device__ __forceinline__ void xflag(char * hown, const char * hpeer, const int t) {
    const int s = t & 1, tid = threadIdx.x;
    if (tid < 4) {
        *(volatile int *) (hown + s*SLOT + MAXN*4 + tid*64) = t;
        __threadfence_system();
        while (*(const volatile int *) (hpeer + s*SLOT + MAXN*4 + tid*64) != t) {}
    }
    __syncthreads();
}
static __global__ void k_ar(char * hown, const char * hpeer, float4 * x, float4 * y, int n, int * ctr) {
    const int tid = threadIdx.x, n4 = n/4, t = *(volatile int *) ctr + 1, s = t & 1;
    for (int i = tid; i < n4; i += blockDim.x) ((float4 *) (hown + s*SLOT))[i] = x[i];
    __threadfence_system(); __syncthreads();
    xflag(hown, hpeer, t);
    const float4 * p = (const float4 *) (hpeer + s*SLOT);
    for (int i = tid; i < n4; i += blockDim.x) { float4 a = x[i], b = ld_cv(p + i); a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; y[i] = a; }
    __syncthreads();
    if (tid == 0) *ctr = t;
}
struct hf_args {
    const char * Wd; const char * Wu; const float * xn; float * lo; float * silu; float * dst; int * ctr;
    int64_t s_xn_tok, s_lo_tok, s_silu_tok, s_dst_tok; int nrows, n_silu, n_embd; float scale_lo, scale_pre;
};

// PF1: next hc_down weights loaded ahead; PF2: same for hc_up; EARLY: first hc_up weights loaded before the barrier
template <int RPW, int MINB, int NC, bool PF1, bool PF2, bool EARLY>
static __global__ void __launch_bounds__(512, MINB) hc_fused(const hf_args a) {
    constexpr int NW = 16, V = RPW*NC, VP = kg_p2<V>::v;
    __shared__ float red[2][NW][VP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int epoch = *(const volatile int *) a.ctr;
    {
        const int sub = tid & 1, b = tid >> 1;
        const int64_t rs = 256*34, qoff = 2*256 + 32*b + 16*sub;
        float4 xv[NC][4];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 * xp = (const float4 *) (a.xn + c*a.s_xn_tok + 32*b + 16*sub);
#pragma unroll
            for (int i = 0; i < 4; ++i) xv[c][i] = __ldg(xp + i);
        }
        const int ngroups = (a.nrows + RPW - 1)/RPW;
        int buf = 0;
        uint4 pq; half pd;
        auto ld = [&](const int row) {
            const char * rp = a.Wd + (int64_t) min(row, a.nrows - 1)*rs;
            pd = __ldg((const half *) rp + b); pq = __ldg((const uint4 *) (rp + qoff));
        };
        if (PF1 && (int) blockIdx.x < ngroups) ld(blockIdx.x*RPW);
        for (int g = blockIdx.x; g < ngroups; g += gridDim.x) {
            const int row0 = g*RPW;
            float acc[VP];
#pragma unroll
            for (int v = 0; v < VP; ++v) acc[v] = 0.0f;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                uint4 q; float d;
                if (PF1) {
                    q = pq; d = __half2float(pd);
                    if (r + 1 < RPW) ld(row0 + r + 1);
                    else if (g + (int) gridDim.x < ngroups) ld((g + gridDim.x)*RPW);
                } else { ld(row0 + r); q = pq; d = __half2float(pd); }
                const uint32_t ws[4] = {q.x, q.y, q.z, q.w};
                float s[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float f0, f1, f2, f3; kg_i8x4_to_f4(ws[i], f0, f1, f2, f3);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        s[c] = fmaf(f0, xv[c][i].x, s[c]); s[c] = fmaf(f1, xv[c][i].y, s[c]);
                        s[c] = fmaf(f2, xv[c][i].z, s[c]); s[c] = fmaf(f3, xv[c][i].w, s[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[r*NC + c] = d*s[c];
            }
            int len = VP;
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                if (len > 1) {
                    const bool up = lane & o; const int h = len >> 1;
#pragma unroll
                    for (int i = 0; i < 16; ++i) if (i < h) {
                        const float send = up ? acc[i] : acc[i + h], keep = up ? acc[i + h] : acc[i];
                        acc[i] = keep + __shfl_xor_sync(0xffffffff, send, o, 32);
                    }
                    len = h;
                } else acc[0] += __shfl_xor_sync(0xffffffff, acc[0], o, 32);
            }
            constexpr int SP = 32/VP;
            if (lane % SP == 0) red[buf][warp][lane/SP] = acc[0];
            __syncthreads();
            if (tid < RPW*NC) {
                const int rr = tid/NC, cc = tid % NC, row = row0 + rr;
                if (row < a.nrows) {
                    float u = 0.0f;
#pragma unroll
                    for (int w = 0; w < NW; ++w) u += red[buf][w][tid];
                    u *= a.scale_lo;
                    a.lo[cc*a.s_lo_tok + row] = u;
                    if (row < a.n_silu) a.silu[cc*a.s_silu_tok + row] = u/(1.0f + expf(-u));
                }
            }
            buf ^= 1;
        }
    }
    // phase 2 state
    const int ll = lane & 15, sub = lane >> 4, b = ll >> 1, hb = ll & 1;
    float pd[2]; uint4 pq[2];
    auto ld2 = [&](const int ie) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const char * rp = a.Wu + (int64_t) ((2*sub + h)*a.n_embd + ie)*272;
            pd[h] = __half2float(__ldg((const half *) rp + b)); pq[h] = __ldg((const uint4 *) (rp + 16 + 32*b + 16*hb));
        }
    };
    int ie = blockIdx.x*NW + warp;
    const int step = gridDim.x*NW;
    if (EARLY) ld2(ie);
    // barrier over the grid
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        atomicAdd(a.ctr + 1, 1);
        while (*(const volatile int *) (a.ctr + 1) - epoch < (int) gridDim.x) {}
    }
    __syncthreads();
    // x of phase 2 was written by this kernel: one global read per block into shared memory. Every warp reading it with plain
    // global loads costs 14 us (480 warps on the same 2 KB of L2).
    __shared__ float4 sx[NC][64];
    if (tid < 64*NC) sx[tid/64][tid % 64] = ((const float4 *) (a.silu + (tid/64)*a.s_silu_tok))[tid % 64];
    __syncthreads();
    float4 xv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) xv[c][i] = sx[c][8*b + 4*hb + i];
    }
    const bool up = lane & 8; const int st = 2*sub + (up ? 1 : 0);
    if (PF2 && !EARLY) ld2(ie);
    for (; ie < a.n_embd; ie += step) {
        if (!PF2 && !(EARLY && ie < step)) ld2(ie);
        const uint4 q[2] = {pq[0], pq[1]}; const float d[2] = {pd[0], pd[1]};
        if (PF2 && ie + step < a.n_embd) ld2(ie + step);
        float s[2][NC], xx[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) xx[c] = __ldg(a.xn + st*a.n_embd + c*a.s_xn_tok + ie);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t w[4] = {q[h].x, q[h].y, q[h].z, q[h].w};
#pragma unroll
            for (int c = 0; c < NC; ++c) s[h][c] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float f0, f1, f2, f3; kg_i8x4_to_f4(w[i], f0, f1, f2, f3);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s[h][c] = fmaf(f0, xv[c][i].x, s[h][c]); s[h][c] = fmaf(f1, xv[c][i].y, s[h][c]);
                    s[h][c] = fmaf(f2, xv[c][i].z, s[h][c]); s[h][c] = fmaf(f3, xv[c][i].w, s[h][c]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) s[h][c] *= d[h];
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float t = (up ? s[1][c] : s[0][c]) + __shfl_xor_sync(0xffffffff, up ? s[0][c] : s[1][c], 8);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);
            float v = xx[c]*(1.0f/(1.0f + expf(-t)));
#pragma unroll
            for (int o = 8; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) a.dst[c*a.s_dst_tok + ie] = a.scale_pre*v;
        }
    }
    __syncthreads();
    if (tid == 0) { // last block out publishes the next epoch: ctr[1] keeps growing, ctr[0] follows
        __threadfence();
        if (atomicAdd(a.ctr + 2, 1) == (int) gridDim.x - 1) { a.ctr[2] = 0; a.ctr[0] = epoch + gridDim.x; }
    }
}

static __device__ __forceinline__ void kpf(const char * p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
struct hb_args {
    const char * Wd; const char * Wu; const float * xn; float * lo; float * silu; float * dst; int * ctr;
    int64_t s_xn_tok, s_lo_tok, s_silu_tok, s_dst_tok; int nrows, n_silu, n_embd; float scale_lo, scale_pre; float * x; const float * res; const float * post; const float * gam; float * out; float * xnw; float eps; ggml_cuda_ar_dev_args ar;
};

// PF1: next hc_down weights loaded ahead; PF2: same for hc_up; EARLY: first hc_up weights loaded before the barrier
template <int RPW, int MINB, int NC, bool PF1, bool PF2, bool EARLY, int L1P, int L2P>
static __global__ void __launch_bounds__(512, MINB) hc_site(const hb_args a) {
    constexpr int NW = 16, V = RPW*NC, VP = kg_p2<V>::v;
    __shared__ float red[2][NW][VP], r0[NW][4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int epoch = *(const volatile int *) a.ctr;
    {
        const int sub = tid & 1, b = tid >> 1;
        const int64_t rs = 256*34, qoff = 2*256 + 32*b + 16*sub;
        const int ngroups = (a.nrows + RPW - 1)/RPW;
        int buf = 0;
        uint4 pq; half pd;
        auto ld = [&](const int row) {
            const char * rp = a.Wd + (int64_t) min(row, a.nrows - 1)*rs;
            pd = __ldg((const half *) rp + b); pq = __ldg((const uint4 *) (rp + qoff));
        };
        if (PF1 && (int) blockIdx.x < ngroups) ld(blockIdx.x*RPW);
        // phase 0: AllReduce + hc_post + rms_norm by blocks 0..NC-1 (kg_ar_hc_post_rms_norm_f32); the others hold their first weights
        if ((int) blockIdx.x < NC) {
            constexpr int HC = 4;
            const int t = blockIdx.x, token = kg_ar_dt_token(a.ar), slot = token & 1, ne = a.n_embd;
            float4 * xr = (float4 *) (a.x + t*ne) + tid;
            float4 xs = *xr;
            const int i4 = t*(ne/4) + tid;
            ((float4 *) (a.ar.host_mine + (size_t) slot*KG_AR_DT_MAX_ELEMS))[i4] = xs;
            __threadfence_system(); __syncthreads();
            if (tid < KG_AR_DT_FLAGS) {
                if (tid % NC == t) *(volatile int *) (a.ar.arr_mine + slot*KG_AR_DT_SLOT_INTS + tid*KG_AR_DT_FLAG_INTS) = token;
                __threadfence_system();
                const volatile int * fl = (const volatile int *) (a.ar.arr_other + slot*KG_AR_DT_SLOT_INTS + tid*KG_AR_DT_FLAG_INTS);
                while (*fl != token) {}
            }
            __syncthreads();
            const float4 o = kg_ar_ld_cv_f4((const float4 *) (a.ar.host_other + (size_t) slot*KG_AR_DT_MAX_ELEMS) + i4);
            xs = make_float4(xs.x + o.x, xs.y + o.y, xs.z + o.z, xs.w + o.w);
            float4 v[HC]; float ss[HC];
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                const float p = 2.0f*(1.0f/(1.0f + expf(-(1.0f*a.post[t*a.s_lo_tok + k]))));
                const float4 r = ((const float4 *) (a.res + (t*HC + k)*ne))[tid];
                v[k] = make_float4(fmaf(xs.x, p, r.x), fmaf(xs.y, p, r.y), fmaf(xs.z, p, r.z), fmaf(xs.w, p, r.w));
                ss[k] = fmaf(v[k].x, v[k].x, fmaf(v[k].y, v[k].y, fmaf(v[k].z, v[k].z, fmaf(v[k].w, v[k].w, 0.0f))));
#pragma unroll
                for (int h = 16; h > 0; h >>= 1) ss[k] += __shfl_xor_sync(0xffffffff, ss[k], h);
                if (lane == 0) r0[warp][k] = ss[k];
            }
            __syncthreads();
            *xr = xs;
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) sum += r0[w][k];
                const float sc = rsqrtf(sum/ne + a.eps);
                const float4 g = ((const float4 *) (a.gam + k*ne))[tid], q = v[k];
                ((float4 *) (a.out + (t*HC + k)*ne))[tid] = q;
                ((float4 *) (a.xnw + (t*HC + k)*ne))[tid] = make_float4(q.x*sc*g.x, q.y*sc*g.y, q.z*sc*g.z, q.w*sc*g.w);
            }
            __threadfence(); __syncthreads();
            if (tid == 0) atomicAdd(a.ctr + 3, 1);
        }
        // rounds 1..L1P of the hc_down rows of this block into L2 while the exchange runs
        if (L1P > 0 && (int) blockIdx.x >= NC) {
#pragma unroll
            for (int k = 1; k <= L1P; ++k) {
                const int row = (blockIdx.x + k*gridDim.x)*RPW + tid/68;
                if (tid < 68*RPW && row < a.nrows) kpf(a.Wd + (int64_t) row*8704 + (tid % 68)*128);
            }
        }
        if (tid == 0) while (*(const volatile int *) (a.ctr + 3) < NC) {}
        __syncthreads();
        float4 xv[NC][4];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 * xp = (const float4 *) (a.xn + c*a.s_xn_tok + 32*b + 16*sub);
#pragma unroll
            for (int i = 0; i < 4; ++i) xv[c][i] = __ldg(xp + i);
        }
        for (int g = blockIdx.x; g < ngroups; g += gridDim.x) {
            const int row0 = g*RPW;
            float acc[VP];
#pragma unroll
            for (int v = 0; v < VP; ++v) acc[v] = 0.0f;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                uint4 q; float d;
                if (PF1) {
                    q = pq; d = __half2float(pd);
                    if (r + 1 < RPW) ld(row0 + r + 1);
                    else if (g + (int) gridDim.x < ngroups) ld((g + gridDim.x)*RPW);
                } else { ld(row0 + r); q = pq; d = __half2float(pd); }
                const uint32_t ws[4] = {q.x, q.y, q.z, q.w};
                float s[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float f0, f1, f2, f3; kg_i8x4_to_f4(ws[i], f0, f1, f2, f3);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        s[c] = fmaf(f0, xv[c][i].x, s[c]); s[c] = fmaf(f1, xv[c][i].y, s[c]);
                        s[c] = fmaf(f2, xv[c][i].z, s[c]); s[c] = fmaf(f3, xv[c][i].w, s[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[r*NC + c] = d*s[c];
            }
            int len = VP;
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                if (len > 1) {
                    const bool up = lane & o; const int h = len >> 1;
#pragma unroll
                    for (int i = 0; i < 16; ++i) if (i < h) {
                        const float send = up ? acc[i] : acc[i + h], keep = up ? acc[i + h] : acc[i];
                        acc[i] = keep + __shfl_xor_sync(0xffffffff, send, o, 32);
                    }
                    len = h;
                } else acc[0] += __shfl_xor_sync(0xffffffff, acc[0], o, 32);
            }
            constexpr int SP = 32/VP;
            if (lane % SP == 0) red[buf][warp][lane/SP] = acc[0];
            __syncthreads();
            if (tid < RPW*NC) {
                const int rr = tid/NC, cc = tid % NC, row = row0 + rr;
                if (row < a.nrows) {
                    float u = 0.0f;
#pragma unroll
                    for (int w = 0; w < NW; ++w) u += red[buf][w][tid];
                    u *= a.scale_lo;
                    a.lo[cc*a.s_lo_tok + row] = u;
                    if (row < a.n_silu) a.silu[cc*a.s_silu_tok + row] = u/(1.0f + expf(-u));
                }
            }
            buf ^= 1;
        }
    }
    // phase 2 state
    const int ll = lane & 15, sub = lane >> 4, b = ll >> 1, hb = ll & 1;
    float pd[2]; uint4 pq[2];
    auto ld2 = [&](const int ie) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const char * rp = a.Wu + (int64_t) ((2*sub + h)*a.n_embd + ie)*272;
            pd[h] = __half2float(__ldg((const half *) rp + b)); pq[h] = __ldg((const uint4 *) (rp + 16 + 32*b + 16*hb));
        }
    };
    int ie = blockIdx.x*NW + warp;
    const int step = gridDim.x*NW;
    if (EARLY) ld2(ie);
    if (L2P > 0) {
#pragma unroll
        for (int k = 1; k <= L2P; ++k) if (ie + k*step < a.n_embd && (lane & 7) < 3) kpf(a.Wu + (int64_t) ((lane >> 3)*a.n_embd + ie + k*step)*272 + (lane & 7)*128);
    }
    // barrier over the grid
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        atomicAdd(a.ctr + 1, 1);
        while (*(const volatile int *) (a.ctr + 1) - epoch < (int) gridDim.x) {}
    }
    __syncthreads();
    // x of phase 2 was written by this kernel: one global read per block into shared memory. Every warp reading it with plain
    // global loads costs 14 us (480 warps on the same 2 KB of L2).
    __shared__ float4 sx[NC][64];
    if (tid < 64*NC) sx[tid/64][tid % 64] = ((const float4 *) (a.silu + (tid/64)*a.s_silu_tok))[tid % 64];
    __syncthreads();
    float4 xv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) xv[c][i] = sx[c][8*b + 4*hb + i];
    }
    const bool up = lane & 8; const int st = 2*sub + (up ? 1 : 0);
    if (PF2 && !EARLY) ld2(ie);
    for (; ie < a.n_embd; ie += step) {
        if (!PF2 && !(EARLY && ie < step)) ld2(ie);
        const uint4 q[2] = {pq[0], pq[1]}; const float d[2] = {pd[0], pd[1]};
        if (PF2 && ie + step < a.n_embd) ld2(ie + step);
        float s[2][NC], xx[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) xx[c] = __ldg(a.xn + st*a.n_embd + c*a.s_xn_tok + ie);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t w[4] = {q[h].x, q[h].y, q[h].z, q[h].w};
#pragma unroll
            for (int c = 0; c < NC; ++c) s[h][c] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float f0, f1, f2, f3; kg_i8x4_to_f4(w[i], f0, f1, f2, f3);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s[h][c] = fmaf(f0, xv[c][i].x, s[h][c]); s[h][c] = fmaf(f1, xv[c][i].y, s[h][c]);
                    s[h][c] = fmaf(f2, xv[c][i].z, s[h][c]); s[h][c] = fmaf(f3, xv[c][i].w, s[h][c]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) s[h][c] *= d[h];
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float t = (up ? s[1][c] : s[0][c]) + __shfl_xor_sync(0xffffffff, up ? s[0][c] : s[1][c], 8);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);
            float v = xx[c]*(1.0f/(1.0f + expf(-t)));
#pragma unroll
            for (int o = 8; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) a.dst[c*a.s_dst_tok + ie] = a.scale_pre*v;
        }
    }
    __syncthreads();
    if (tid == 0) { // last block out publishes the next epoch: ctr[1] keeps growing, ctr[0] follows
        __threadfence();
        if (atomicAdd(a.ctr + 2, 1) == (int) gridDim.x - 1) { a.ctr[2] = 0; a.ctr[3] = 0; a.ar.ctr[0]++; a.ctr[0] = epoch + gridDim.x; }
    }
}

struct hs_args {
    const char * Wd; const char * Wu; const float * xn; float * lo; float * silu; float * dst; int * ctr;
    int64_t s_xn_tok, s_lo_tok, s_silu_tok, s_dst_tok; int nrows, n_silu, n_embd, rank; char * hown; const char * hpeer; float scale_lo, scale_pre;
};

// PF1: next hc_down weights loaded ahead; PF2: same for hc_up; EARLY: first hc_up weights loaded before the barrier
template <int RPW, int MINB, int NC, bool PF1, bool PF2, bool EARLY>
static __global__ void __launch_bounds__(512, MINB) hc_split(const hs_args a) {
    constexpr int NW = 16, V = RPW*NC, VP = kg_p2<V>::v;
    __shared__ float red[2][NW][VP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int epoch = *(const volatile int *) a.ctr;
    const int token = *(const volatile int *) (a.ctr + 3) + 1; // exchange tokens of this kernel: token, token + 1
    {
        const int sub = tid & 1, b = tid >> 1;
        const int64_t rs = 256*34, qoff = 2*256 + 32*b + 16*sub;
        float4 xv[NC][4];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 * xp = (const float4 *) (a.xn + c*a.s_xn_tok + 32*b + 16*sub);
#pragma unroll
            for (int i = 0; i < 4; ++i) xv[c][i] = __ldg(xp + i);
        }
        const int hr = a.nrows/2, rbeg = a.rank*hr; const int ngroups = (hr + RPW - 1)/RPW;
        int buf = 0;
        uint4 pq; half pd;
        auto ld = [&](const int row) {
            const char * rp = a.Wd + (int64_t) (rbeg + min(row, hr - 1))*rs;
            pd = __ldg((const half *) rp + b); pq = __ldg((const uint4 *) (rp + qoff));
        };
        if (PF1 && (int) blockIdx.x < ngroups) ld(blockIdx.x*RPW);
        for (int g = blockIdx.x; g < ngroups; g += gridDim.x) {
            const int row0 = g*RPW;
            float acc[VP];
#pragma unroll
            for (int v = 0; v < VP; ++v) acc[v] = 0.0f;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                uint4 q; float d;
                if (PF1) {
                    q = pq; d = __half2float(pd);
                    if (r + 1 < RPW) ld(row0 + r + 1);
                    else if (g + (int) gridDim.x < ngroups) ld((g + gridDim.x)*RPW);
                } else { ld(row0 + r); q = pq; d = __half2float(pd); }
                const uint32_t ws[4] = {q.x, q.y, q.z, q.w};
                float s[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float f0, f1, f2, f3; kg_i8x4_to_f4(ws[i], f0, f1, f2, f3);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        s[c] = fmaf(f0, xv[c][i].x, s[c]); s[c] = fmaf(f1, xv[c][i].y, s[c]);
                        s[c] = fmaf(f2, xv[c][i].z, s[c]); s[c] = fmaf(f3, xv[c][i].w, s[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[r*NC + c] = d*s[c];
            }
            int len = VP;
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                if (len > 1) {
                    const bool up = lane & o; const int h = len >> 1;
#pragma unroll
                    for (int i = 0; i < 16; ++i) if (i < h) {
                        const float send = up ? acc[i] : acc[i + h], keep = up ? acc[i + h] : acc[i];
                        acc[i] = keep + __shfl_xor_sync(0xffffffff, send, o, 32);
                    }
                    len = h;
                } else acc[0] += __shfl_xor_sync(0xffffffff, acc[0], o, 32);
            }
            constexpr int SP = 32/VP;
            if (lane % SP == 0) red[buf][warp][lane/SP] = acc[0];
            __syncthreads();
            if (tid < RPW*NC) {
                const int rr = tid/NC, cc = tid % NC, row = rbeg + row0 + rr;
                if (row0 + rr < hr) {
                    float u = 0.0f;
#pragma unroll
                    for (int w = 0; w < NW; ++w) u += red[buf][w][tid];
                    u *= a.scale_lo;
                    a.lo[cc*a.s_lo_tok + row] = u;
                    if (row < a.n_silu) a.silu[cc*a.s_silu_tok + row] = u/(1.0f + expf(-u));
                }
            }
            buf ^= 1;
        }
    }
    // phase 2 state
    const int ll = lane & 15, sub = lane >> 4, b = ll >> 1, hb = ll & 1;
    float pd[2]; uint4 pq[2];
    auto ld2 = [&](const int ie) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const char * rp = a.Wu + (int64_t) ((2*sub + h)*a.n_embd + ie)*272;
            pd[h] = __half2float(__ldg((const half *) rp + b)); pq[h] = __ldg((const uint4 *) (rp + 16 + 32*b + 16*hb));
        }
    };
    const int ibeg = a.rank*a.n_embd/2, iend = ibeg + a.n_embd/2;
    int ie = ibeg + blockIdx.x*NW + warp;
    const int step = gridDim.x*NW;
    if (EARLY && ie < iend) ld2(ie);
    // exchange 1: every block's rows are in host memory -> block 0 signals, waits for the peer, copies its rows, releases the grid
    __threadfence();
    __syncthreads();
    if (blockIdx.x == 0) {
        if (tid == 0) { atomicAdd(a.ctr + 1, 1); while (*(const volatile int *) (a.ctr + 1) - epoch < (int) gridDim.x) {} }
        __syncthreads();
        const int hr = a.nrows/2, obeg = (1 - a.rank)*hr;
        if (tid < hr*NC) ((float *) (a.hown + (token & 1)*SLOT))[tid] = a.lo[(tid/hr)*a.s_lo_tok + a.rank*hr + tid % hr];
        __threadfence_system(); __syncthreads();
        xflag(a.hown, a.hpeer, token);
        const float * hp = (const float *) (a.hpeer + (token & 1)*SLOT);
        if (tid < hr*NC) {
            const int cc = tid/hr, r = tid % hr, row = obeg + r;
            const float u = ld_cv1(hp + tid);
            a.lo[cc*a.s_lo_tok + row] = u;
            if (row < a.n_silu) a.silu[cc*a.s_silu_tok + row] = u/(1.0f + expf(-u));
        }
        __threadfence(); __syncthreads();
        if (tid == 0) *(volatile int *) (a.ctr + 4) = token;
    } else {
        if (tid == 0) { atomicAdd(a.ctr + 1, 1); while (*(const volatile int *) (a.ctr + 4) != token) {} }
    }
    __syncthreads();
    // x of phase 2 was written by this kernel: one global read per block into shared memory. Every warp reading it with plain
    // global loads costs 14 us (480 warps on the same 2 KB of L2).
    __shared__ float4 sx[NC][64];
    if (tid < 64*NC) sx[tid/64][tid % 64] = ((const float4 *) (a.silu + (tid/64)*a.s_silu_tok))[tid % 64];
    __syncthreads();
    float4 xv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) xv[c][i] = sx[c][8*b + 4*hb + i];
    }
    const bool up = lane & 8; const int st = 2*sub + (up ? 1 : 0);
    if (PF2 && !EARLY) ld2(ie);
    for (; ie < iend; ie += step) {
        if (!PF2 && !(EARLY && ie < ibeg + step)) ld2(ie);
        const uint4 q[2] = {pq[0], pq[1]}; const float d[2] = {pd[0], pd[1]};
        if (PF2 && ie + step < iend) ld2(ie + step);
        float s[2][NC], xx[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) xx[c] = __ldg(a.xn + st*a.n_embd + c*a.s_xn_tok + ie);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t w[4] = {q[h].x, q[h].y, q[h].z, q[h].w};
#pragma unroll
            for (int c = 0; c < NC; ++c) s[h][c] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float f0, f1, f2, f3; kg_i8x4_to_f4(w[i], f0, f1, f2, f3);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s[h][c] = fmaf(f0, xv[c][i].x, s[h][c]); s[h][c] = fmaf(f1, xv[c][i].y, s[h][c]);
                    s[h][c] = fmaf(f2, xv[c][i].z, s[h][c]); s[h][c] = fmaf(f3, xv[c][i].w, s[h][c]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) s[h][c] *= d[h];
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float t = (up ? s[1][c] : s[0][c]) + __shfl_xor_sync(0xffffffff, up ? s[0][c] : s[1][c], 8);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);
            float v = xx[c]*(1.0f/(1.0f + expf(-t)));
#pragma unroll
            for (int o = 8; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) { v *= a.scale_pre; a.dst[c*a.s_dst_tok + ie] = v; }
        }
    }
    __threadfence();
    __syncthreads();
    // exchange 2 by the last block out: the peer's half of dst
    __shared__ int last;
    if (tid == 0) last = atomicAdd(a.ctr + 2, 1) == (int) gridDim.x - 1;
    __syncthreads();
    if (last) {
        const int m4 = a.rank*(a.n_embd/8);
        for (int i = tid; i < a.n_embd/8*NC; i += 512) ((float4 *) (a.hown + ((token + 1) & 1)*SLOT))[i] = ((const float4 *) (a.dst + (i/(a.n_embd/8))*a.s_dst_tok))[m4 + i % (a.n_embd/8)];
        __threadfence_system(); __syncthreads();
        xflag(a.hown, a.hpeer, token + 1);
        const float4 * hp = (const float4 *) (a.hpeer + ((token + 1) & 1)*SLOT);
        const int h4 = a.n_embd/8, o4 = (1 - a.rank)*h4;
        for (int i = tid; i < h4*NC; i += 512) ((float4 *) (a.dst + (i/h4)*a.s_dst_tok))[o4 + i % h4] = ld_cv(hp + i);
        __threadfence(); __syncthreads();
        if (tid == 0) { a.ctr[2] = 0; a.ctr[3] = token + 1; a.ctr[0] = epoch + gridDim.x; }
    }
}

static constexpr int N = 2048, NT = 16, NC = 2;
struct dev { char * WD, * WU; float * X, * LO, * SI, * D, * Y; int * CTR, * CA; char * H, * HA; char * CW; float * CX, * CY; int nsm; bool k37; } G[2];
static void dn(int d, int i) {
    dev & g = G[d]; kg_args a = {}; a.W = g.WD + (size_t) ((i*7) % NT)*(260*8704); a.x = g.X + (i % 4)*4*8192; a.y = g.LO; a.nb = 256; a.row_stride = 8704; a.nrows = 260;
    a.s_x_tok = 8192; a.s_y_tok = 260; a.fused_out = true; a.out_scale = 0.25f; a.y_silu = g.SI; a.n_silu = 256; a.s_silu_tok = 256;
    if (g.k37) kepler_gemv_q8r_t2<16, 2, 1, 1, 2, true, false, true><<<2*g.nsm, 512>>>(a); else kepler_gemv_q8r_t2<16, 2, 1, 2, 2, false, false, true><<<2*g.nsm, 512>>>(a);
    kg_args u = {}; u.W = g.WU + (size_t) ((i*7) % NT)*(8192*272); u.x = g.SI; u.row_stride = 272; u.nrows = 8192; u.nb = 8; u.s_x_tok = 256;
    kepler_gemv_q8r_hc_pre_t2<4, 6, NC><<<N/4, 128>>>(u, a.x, g.D, N, (int64_t) N, (int64_t) 4*N, (int64_t) N, 0.25f);
}
template <typename A> static A mk(int d, int i) {
    dev & g = G[d]; A a = {}; a.Wd = g.WD + (size_t) ((i*7) % NT)*(260*8704); a.Wu = g.WU + (size_t) ((i*7) % NT)*(8192*272); a.xn = g.X + (i % 4)*4*8192; a.lo = g.LO; a.silu = g.SI; a.dst = g.D; a.ctr = g.CTR;
    a.s_xn_tok = 8192; a.s_lo_tok = 260; a.s_silu_tok = 256; a.s_dst_tok = N; a.nrows = 260; a.n_silu = 256; a.n_embd = N; a.scale_lo = 0.25f; a.scale_pre = 0.25f; return a;
}
template <int R, int M, bool P1, bool P2, bool E> static void sp(int d, int i, int occ) {
    hs_args a = mk<hs_args>(d, i); a.rank = d; a.hown = G[d].H; a.hpeer = G[1 - d].H;
    hc_split<R, M, NC, P1, P2, E><<<occ*G[d].nsm, 512>>>(a);
}
static void fill(int d, int i) { cold_w = G[d].CW; cold_x = G[d].CX; cold_y = G[d].CY; cold_fill(i); }
template <typename F> static double tm(F f, bool cold, bool ar) {
    double best = 1e9; const int n = 300;
    for (int r = 0; r < 5; ++r) {
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d)); if (cold) fill(d, i);
            if (ar) k_ar<<<1, 512>>>(G[d].HA, G[1 - d].HA, (float4 *) G[d].X, (float4 *) G[d].Y, 4096, G[d].CA);
            f(d, i);
        }
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/n);
    }
    return best;
}

static float * RES[2], * GAM[2], * OUT[2], * XN[2], * XIN[2]; static int * ACT[2]; static float * HD[2]; static int * HF[2];
static ggml_cuda_ar_dev_args ara(int d) { ggml_cuda_ar_dev_args a = {}; a.ctr = ACT[d]; a.host_mine = HD[d]; a.host_other = HD[1 - d]; a.arr_mine = HF[d]; a.arr_other = HF[1 - d]; return a; }
// production: AR + hc_post + norm, hc_down, hc_up + pre
static void prod3(int d, int i) {
    dev & g = G[d]; const int ne = N;
    kg_ar_hc_post_rms_norm_f32<512, 4, 1, 0><<<NC, 512>>>(XIN[d], true, false, RES[d], g.LO + 256, GAM[d], OUT[d], XN[d], ne, (int64_t) ne, (int64_t) 4*ne, (int64_t) 1, (int64_t) 260, (int64_t) ne, (int64_t) 4*ne, (int64_t) ne, (int64_t) 4*ne, (int64_t) ne, 1.0f, 2.0f, 1e-6f, ara(d));
    float * sv = g.X; g.X = XN[d] - (size_t) (i % 4)*4*8192; dn(d, i); g.X = sv;
}
template <int R, int M, bool P1, bool P2, bool E, int L1P = 0, int L2P = 0> static void site(int d, int i, int occ) {
    hb_args a = mk<hb_args>(d, i); a.xn = XN[d]; a.xnw = XN[d]; a.x = XIN[d]; a.res = RES[d]; a.post = G[d].LO + 256; a.gam = GAM[d]; a.out = OUT[d]; a.eps = 1e-6f; a.ar = ara(d);
    hc_site<R, M, NC, P1, P2, E, L1P, L2P><<<occ*G[d].nsm, 512>>>(a);
}
static void mirr(int d, int i) {
    dev & g = G[d]; const int ne = N;
    kg_ar_hc_post_rms_norm_f32<512, 4, 1, 0><<<NC, 512>>>(XIN[d], true, false, RES[d], g.LO + 256, GAM[d], OUT[d], XN[d], ne, (int64_t) ne, (int64_t) 4*ne, (int64_t) 1, (int64_t) 260, (int64_t) ne, (int64_t) 4*ne, (int64_t) ne, (int64_t) 4*ne, (int64_t) ne, 1.0f, 2.0f, 1e-6f, ara(d));
    hf_args a = mk<hf_args>(d, i); a.xn = XN[d]; hc_fused<2, 2, NC, true, true, true><<<2*g.nsm, 512>>>(a);
}
template <typename F> static void rep3(const char * nm, F f) {
    int bad = 0; std::vector<float> x0(N*NC);
    for (int i = 0; i < 8; ++i) {
        std::vector<float> r[2], q[2], o(N*NC), p(N*NC*4);
        for (int pass = 0; pass < 2; ++pass) {
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMemcpy(XIN[d], G[d].X + (d + i)*4096, N*NC*4, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(G[d].LO, G[d].X + 777, 4160, cudaMemcpyDeviceToDevice)); CK(cudaMemset(G[d].D, 0, N*NC*4)); CK(cudaMemset(XN[d], 0, N*NC*16)); }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); if (pass) f(d, i); else prod3(d, i); }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(o.data(), G[d].D, N*NC*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(p.data(), OUT[d], N*NC*16, cudaMemcpyDeviceToHost));
                if (!pass) { r[d] = o; q[d] = p; } else { bad += memcmp(r[d].data(), o.data(), N*NC*4) != 0; bad += memcmp(q[d].data(), p.data(), N*NC*16) != 0; } }
        }
    }
    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMemset(XIN[d], 0, N*NC*4)); }
    const double w = tm(f, false, false), c = tm(f, true, false), z = tm([](int, int) {}, true, false);
    printf("  whole site: %-28s warm %6.2f  cold %6.2f us  different outputs %d\n", nm, w, c - z, bad); fflush(stdout);
}
static double b0, b1;
template <typename F> static void rep(const char * nm, F f) {
    int bad = 0;
    for (int i = 0; i < 8; ++i) {
        std::vector<float> r[2], o(N*NC), l0(260*NC), l1(260*NC);
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); dn(d, i); r[d].resize(N*NC); CK(cudaMemcpy(r[d].data(), G[d].D, N*NC*4, cudaMemcpyDeviceToHost)); CK(cudaMemset(G[d].D, 0, N*NC*4)); CK(cudaMemset(G[d].SI, 0, 2048)); }
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); f(d, i); }
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMemcpy(o.data(), G[d].D, N*NC*4, cudaMemcpyDeviceToHost)); for (int k = 0; k < N*NC; ++k) bad += memcmp(&o[k], &r[d][k], 4) != 0; }
    }
    printf("  %-34s warm %6.2f  cold %6.2f us  diff bits %d\n", nm, tm(f, false, true) - b0, tm(f, true, true) - b1, bad); fflush(stdout);
}
int main() {
    srand(1); std::vector<char> hd, hu; std::vector<float> x(4*4*8192); for (auto & v : x) v = rand()/(float) RAND_MAX*2 - 1;
    auto gen = [&](std::vector<char> & h, size_t rows, int nb) { const size_t rs = nb*34; h.resize(rows*rs*NT);
        for (size_t r = 0; r < rows*NT; ++r) { char * q = h.data() + r*rs; for (int b = 0; b < nb; ++b) ((uint16_t *) q)[b] = 0x0400 + rand() % 0x1000; for (size_t i = 2*nb; i < rs; ++i) q[i] = (char) (rand() % 255 - 127); } };
    gen(hd, 260, 256); gen(hu, 8192, 8);
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d)); dev & g = G[d]; cudaDeviceProp p; cudaGetDeviceProperties(&p, d); g.nsm = p.multiProcessorCount; g.k37 = p.minor == 7; printf("rank %d: %s\n", d, p.name);
        CK(cudaMalloc(&g.WD, hd.size())); CK(cudaMemcpy(g.WD, hd.data(), hd.size(), cudaMemcpyHostToDevice)); CK(cudaMalloc(&g.WU, hu.size())); CK(cudaMemcpy(g.WU, hu.data(), hu.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&g.X, x.size()*4)); CK(cudaMemcpy(g.X, x.data(), x.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&g.LO, 1 << 16)); CK(cudaMalloc(&g.SI, 1 << 16)); CK(cudaMalloc(&g.D, 1 << 16)); CK(cudaMalloc(&g.Y, 1 << 16)); CK(cudaMalloc(&g.CTR, 256)); CK(cudaMemset(g.CTR, 0, 256)); CK(cudaMalloc(&g.CA, 256)); CK(cudaMemset(g.CA, 0, 256));
        CK(cudaHostAlloc((void **) &g.H, 2*SLOT, cudaHostAllocMapped | cudaHostAllocPortable)); memset(g.H, 0, 2*SLOT); CK(cudaHostAlloc((void **) &g.HA, 2*SLOT, cudaHostAllocMapped | cudaHostAllocPortable)); memset(g.HA, 0, 2*SLOT);
        cold_init(); g.CW = cold_w; g.CX = cold_x; g.CY = cold_y;
    }
    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMalloc(&RES[d], N*16*4)); CK(cudaMemcpy(RES[d], x.data() + 5000, N*NC*16, cudaMemcpyHostToDevice)); CK(cudaMalloc(&GAM[d], N*16)); CK(cudaMemcpy(GAM[d], x.data() + 40000, N*16, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&OUT[d], N*64)); CK(cudaMalloc(&XN[d], N*64)); CK(cudaMalloc(&XIN[d], N*16)); CK(cudaMalloc(&ACT[d], 256)); CK(cudaMemset(ACT[d], 0, 256));
        CK(cudaHostAlloc((void **) &HD[d], 2*KG_AR_DT_MAX_ELEMS*4, cudaHostAllocMapped | cudaHostAllocPortable)); CK(cudaHostAlloc((void **) &HF[d], 4096, cudaHostAllocMapped | cudaHostAllocPortable)); memset(HF[d], 0, 4096); }
    rep3("production, 3 kernels", prod3);
    rep3("AR kernel + fused pair", mirr);
    rep3("one kernel R2 pf11 early", [](int d, int i) { site<2, 2, true, true, true>(d, i, 2); });
    rep3("L2 prefetch down 1", [](int d, int i) { site<2, 2, true, true, true, 1, 0>(d, i, 2); });
    rep3("L2 prefetch down 2", [](int d, int i) { site<2, 2, true, true, true, 2, 0>(d, i, 2); });
    rep3("L2 prefetch up 1", [](int d, int i) { site<2, 2, true, true, true, 0, 1>(d, i, 2); });
    rep3("L2 prefetch up 2", [](int d, int i) { site<2, 2, true, true, true, 0, 2>(d, i, 2); });
    rep3("L2 prefetch 2 + 2", [](int d, int i) { site<2, 2, true, true, true, 2, 2>(d, i, 2); });
    rep3("K40c 3 blocks/SMX", [](int d, int i) { site<2, 2, true, true, true>(d, i, d ? 3 : 2); });
    rep3("K40c 4 blocks/SMX", [](int d, int i) { site<2, 2, true, true, true>(d, i, d ? 4 : 2); });
    rep3("one kernel R2 pf11 early", [](int d, int i) { site<2, 2, true, true, true>(d, i, 2); });
    rep3("production, 3 kernels", prod3);
}
