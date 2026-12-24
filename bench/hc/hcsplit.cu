// hc_down_inject + scale + silu + hc_up + HC_PRE on two cards: production pair of kernels (all work on both cards) vs one kernel,
// mirrored, vs one kernel per card doing half of the rows of each matrix with the exchanges through host memory inside.
// Every site is preceded by a 4096-float AllReduce kernel, as in the graph. NC = 2 tokens.
#include "cold.cuh"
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
    b0 = tm([](int, int) {}, false, true); b1 = tm([](int, int) {}, true, true);
    printf("  AR alone %.2f us, AR after the filler %.2f us (subtracted below)\n", b0, b1);
    rep("production pair", dn);
    rep("mirrored one kernel R2 pf11 early", [](int d, int i) { hc_fused<2, 2, NC, true, true, true><<<2*G[d].nsm, 512>>>(mk<hf_args>(d, i)); });
    rep("split R2 pf11 early", [](int d, int i) { sp<2, 2, true, true, true>(d, i, 2); });
    rep("split R2 pf01 early", [](int d, int i) { sp<2, 2, false, true, true>(d, i, 2); });
    rep("split R2 pf10 early", [](int d, int i) { sp<2, 2, true, false, true>(d, i, 2); });
    rep("split R2 pf10", [](int d, int i) { sp<2, 2, true, false, false>(d, i, 2); });
    rep("split R1 pf11 early", [](int d, int i) { sp<1, 2, true, true, true>(d, i, 2); });
    rep("split R1 pf00", [](int d, int i) { sp<1, 2, false, false, false>(d, i, 2); });
    rep("production pair", dn);
}
