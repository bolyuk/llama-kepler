// kepler_hc_site_q8r before / after keeping the addresses in registers, both cards at once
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
template <int NC>
static __global__ void __launch_bounds__(512, 2) old_hc_site(const kg_hc_site_args a) {
    constexpr int NW = 16, RPW = 2, HC = 4, NE = 2048, VP = kg_p2<RPW*NC>::v;
    __shared__ float  red[2][NW][VP];
    __shared__ float  nrm[NW][HC];
    __shared__ float4 sx[NC][64];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int * ctr = a.ar.ctr + 3;
    const int token = kg_ar_dt_token(a.ar);
    {
        const int sub = tid & 1, b = tid >> 1, ngroups = (a.nrows + RPW - 1)/RPW;
        const int64_t rs = 256*34, qoff = 2*256 + 32*b + 16*sub;
        uint4 pq;
        half  pd;
        const auto load = [&](const int row) {
            const char * rp = a.Wd + (int64_t) min(row, a.nrows - 1)*rs;
            pd = __ldg((const half *) rp + b);
            pq = __ldg((const uint4 *) (rp + qoff));
        };
        load(blockIdx.x*RPW);

        if ((int) blockIdx.x < NC) {
            const int t = blockIdx.x, slot = token & 1, i4 = t*(NE/4) + tid;
            float4 * xr = (float4 *) (a.x + t*NE) + tid;
            float4 xs = *xr;
            ((float4 *) (a.ar.host_mine + (size_t) slot*KG_AR_DT_MAX_ELEMS))[i4] = xs;
            __threadfence_system();
            __syncthreads();
            if (tid < KG_AR_DT_FLAGS) {
                if (tid % NC == t) {
                    *(volatile int *) (a.ar.arr_mine + slot*KG_AR_DT_SLOT_INTS + tid*KG_AR_DT_FLAG_INTS) = token;
                }
                __threadfence_system();
                const volatile int * f = (const volatile int *) (a.ar.arr_other + slot*KG_AR_DT_SLOT_INTS + tid*KG_AR_DT_FLAG_INTS);
                while (*f != token) {
                }
            }
            __syncthreads();
            const float4 o = kg_ar_ld_cv_f4((const float4 *) (a.ar.host_other + (size_t) slot*KG_AR_DT_MAX_ELEMS) + i4);
            xs = make_float4(xs.x + o.x, xs.y + o.y, xs.z + o.z, xs.w + o.w);
            float4 v[HC];
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                const float  p = a.gate_out * (1.0f / (1.0f + expf(-(a.gate_in * a.inject[s*a.s_inj + t*a.s_inj_tok]))));
                const float4 r = ((const float4 *) (a.residual + (t*HC + s)*NE))[tid];
                const float4 q = make_float4(fmaf(xs.x, p, r.x), fmaf(xs.y, p, r.y), fmaf(xs.z, p, r.z), fmaf(xs.w, p, r.w));
                v[s] = q;
                float ss = fmaf(q.x, q.x, fmaf(q.y, q.y, fmaf(q.z, q.z, fmaf(q.w, q.w, 0.0f))));
#pragma unroll
                for (int h = 16; h > 0; h >>= 1) {
                    ss += __shfl_xor_sync(0xffffffff, ss, h);
                }
                if (lane == 0) {
                    nrm[warp][s] = ss;
                }
            }
            __syncthreads();
            if (a.cross_block) { // the outputs alias rows another token's block reads
                if (tid == 0) {
                    __threadfence();
                    atomicAdd(ctr, 1);
                    kg_grid_wait(ctr, NC);
                }
                __syncthreads();
            }
            if (a.write_x) {
                *xr = xs;
            }
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) {
                    sum += nrm[w][s];
                }
                const float  scale = rsqrtf(sum / NE + a.eps);
                const float4 g = ((const float4 *) (a.gamma + s*NE))[tid], q = v[s];
                ((float4 *) (a.post + (t*HC + s)*NE))[tid] = q;
                ((float4 *) (a.xn   + (t*HC + s)*NE))[tid] = make_float4(q.x*scale*g.x, q.y*scale*g.y, q.z*scale*g.z, q.w*scale*g.w);
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                atomicAdd(ctr + 1, 1);
            }
        }
        if (tid == 0) {
            kg_grid_wait(ctr + 1, NC);
        }
        __syncthreads();

        // xn was written by this kernel, but nothing read it through the texture cache before
        float4 xv[NC][4];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 * xp = (const float4 *) (a.xn + c*HC*NE + 32*b + 16*sub);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xv[c][i] = __ldg(xp + i);
            }
        }
        int buf = 0;
        for (int g = blockIdx.x; g < ngroups; g += gridDim.x) {
            const int row0 = g*RPW;
            float acc[VP];
#pragma unroll
            for (int v = 0; v < VP; ++v) {
                acc[v] = 0.0f;
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint4 q = pq;
                const float d = __half2float(pd);
                if (r + 1 < RPW) {
                    load(row0 + r + 1);
                } else if (g + (int) gridDim.x < ngroups) {
                    load((g + gridDim.x)*RPW);
                }
                const uint32_t ws[4] = {q.x, q.y, q.z, q.w};
                float s[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s[c] = 0.0f;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float f0, f1, f2, f3;
                    kg_i8x4_to_f4(ws[i], f0, f1, f2, f3);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        s[c] = fmaf(f0, xv[c][i].x, s[c]);
                        s[c] = fmaf(f1, xv[c][i].y, s[c]);
                        s[c] = fmaf(f2, xv[c][i].z, s[c]);
                        s[c] = fmaf(f3, xv[c][i].w, s[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    acc[r*NC + c] = d * s[c];
                }
            }
            int len = VP;
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                if (len > 1) {
                    const bool up = lane & o;
                    const int  h  = len >> 1;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        if (i < h) {
                            const float send = up ? acc[i] : acc[i + h];
                            const float keep = up ? acc[i + h] : acc[i];
                            acc[i] = keep + __shfl_xor_sync(0xffffffff, send, o, 32);
                        }
                    }
                    len = h;
                } else {
                    acc[0] += __shfl_xor_sync(0xffffffff, acc[0], o, 32);
                }
            }
            constexpr int SP = 32 / VP;
            if (lane % SP == 0) {
                red[buf][warp][lane / SP] = acc[0];
            }
            __syncthreads();
            if (tid < RPW*NC) {
                const int c = tid % NC, row = row0 + tid / NC;
                if (row < a.nrows) {
                    float u = 0.0f;
#pragma unroll
                    for (int w = 0; w < NW; ++w) {
                        u += red[buf][w][tid];
                    }
                    u *= a.scale_lo;
                    a.lo[c*a.s_lo_tok + row] = u;
                    if (row < a.n_silu) {
                        a.silu[c*a.s_silu_tok + row] = u / (1.0f + expf(-u));
                    }
                }
            }
            buf ^= 1;
        }
    }

    const int ll = lane & 15, sub = lane >> 4, b = ll >> 1, hb = ll & 1, step = gridDim.x*NW;
    float pd[2];
    uint4 pq[2];
    const auto load = [&](const int ie) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const char * rp = a.Wu + (int64_t) ((2*sub + h)*NE + ie)*(8*34);
            pd[h] = __half2float(__ldg((const half *) rp + b));
            pq[h] = __ldg((const uint4 *) (rp + 16 + 32*b + 16*hb));
        }
    };
    int ie = blockIdx.x*NW + warp;
    load(ie); // the grid has at most NE warps
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        atomicAdd(ctr + 2, 1);
        kg_grid_wait(ctr + 2, gridDim.x);
    }
    __syncthreads();
    // One read of the silu output per block, uncached. With plain loads in every warp (480 warps, the same 2 KB of L2) the
    // phase takes 14 us longer.
    if (tid < 64*NC) {
        sx[tid / 64][tid % 64] = kg_ar_ld_cv_f4((const float4 *) (a.silu + (tid / 64)*a.s_silu_tok) + tid % 64);
    }
    __syncthreads();
    float4 xv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xv[c][i] = sx[c][8*b + 4*hb + i];
        }
    }
    const bool up = lane & 8;
    const int  st = 2*sub + (up ? 1 : 0);
    for (; ie < NE; ie += step) {
        const uint4 q[2] = {pq[0], pq[1]};
        const float d[2] = {pd[0], pd[1]};
        if (ie + step < NE) {
            load(ie + step);
        }
        float s[2][NC];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t w[4] = {q[h].x, q[h].y, q[h].z, q[h].w};
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                s[h][c] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float f0, f1, f2, f3;
                kg_i8x4_to_f4(w[i], f0, f1, f2, f3);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s[h][c] = fmaf(f0, xv[c][i].x, s[h][c]);
                    s[h][c] = fmaf(f1, xv[c][i].y, s[h][c]);
                    s[h][c] = fmaf(f2, xv[c][i].z, s[h][c]);
                    s[h][c] = fmaf(f3, xv[c][i].w, s[h][c]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                s[h][c] *= d[h];
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float t = (up ? s[1][c] : s[0][c]) + __shfl_xor_sync(0xffffffff, up ? s[0][c] : s[1][c], 8);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                t += __shfl_xor_sync(0xffffffff, t, o);
            }
            float v = __ldg(a.xn + (c*HC + st)*NE + ie) * (1.0f / (1.0f + expf(-t)));
#pragma unroll
            for (int o = 8; o < 32; o <<= 1) {
                v += __shfl_xor_sync(0xffffffff, v, o);
            }
            if (lane == 0) {
                a.pre[c*a.s_pre_tok + ie] = a.scale_pre * v;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(ctr + 3, 1) == (int) gridDim.x - 1) { // everyone is past the waits
            ctr[0] = 0;
            ctr[1] = 0;
            ctr[2] = 0;
            ctr[3] = 0;
            a.ar.ctr[0] = token;
            __threadfence();
        }
    }
}

template <int NC>
static __global__ void __launch_bounds__(512, 2) phase_site(const kg_hc_site_args a, unsigned * T) {
    constexpr int NW = 16, RPW = 2, HC = 4, NE = 2048, VP = kg_p2<RPW*NC>::v;
    __shared__ float  red[2][NW][VP];
    __shared__ float  nrm[NW][HC];
    __shared__ float4 sx[NC][64];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int * ctr = a.ar.ctr + 3;
    const int token = kg_ar_dt_token(a.ar);
if (tid == 0) T[blockIdx.x*16 + 0] = clock();

    {
        // nrows is a multiple of RPW (checked by the launcher). W: scale of the lane's block in the first row of the group
        const int sub = tid & 1, b = tid >> 1, ngroups = a.nrows/RPW;
        constexpr uint32_t rs = 256*34;
        const uint32_t qrel = 2*256 + 30*b + 16*sub, wstep = gridDim.x*RPW*rs; // weights relative to the scale; next group
        const char * W = a.Wd + blockIdx.x*RPW*rs + 2*b;
        uint4 pq;
        half  pd;
        const auto load = [&](const char * rp) {
            pd = __ldg((const half *) rp);
            pq = __ldg((const uint4 *) (rp + qrel));
        };
        load(W);

        if ((int) blockIdx.x < NC) {
            const int t = blockIdx.x, slot = token & 1, i4 = t*(NE/4) + tid;
            float4 * xr = (float4 *) (a.x + t*NE) + tid;
            float4 xs = *xr;
            ((float4 *) (a.ar.host_mine + (size_t) slot*KG_AR_DT_MAX_ELEMS))[i4] = xs;
            __threadfence_system();
            __syncthreads();
            if (tid < KG_AR_DT_FLAGS) {
                if (tid % NC == t) {
                    *(volatile int *) (a.ar.arr_mine + slot*KG_AR_DT_SLOT_INTS + tid*KG_AR_DT_FLAG_INTS) = token;
                }
                __threadfence_system();
                const volatile int * f = (const volatile int *) (a.ar.arr_other + slot*KG_AR_DT_SLOT_INTS + tid*KG_AR_DT_FLAG_INTS);
                while (*f != token) {
                }
            }
            __syncthreads();
if (tid == 0) T[blockIdx.x*16 + 1] = clock();

            const float4 o = kg_ar_ld_cv_f4((const float4 *) (a.ar.host_other + (size_t) slot*KG_AR_DT_MAX_ELEMS) + i4);
            xs = make_float4(xs.x + o.x, xs.y + o.y, xs.z + o.z, xs.w + o.w);
            float4 v[HC];
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                const float  p = a.gate_out * (1.0f / (1.0f + expf(-(a.gate_in * a.inject[s*a.s_inj + t*a.s_inj_tok]))));
                const float4 r = ((const float4 *) (a.residual + (t*HC + s)*NE))[tid];
                const float4 q = make_float4(fmaf(xs.x, p, r.x), fmaf(xs.y, p, r.y), fmaf(xs.z, p, r.z), fmaf(xs.w, p, r.w));
                v[s] = q;
                float ss = fmaf(q.x, q.x, fmaf(q.y, q.y, fmaf(q.z, q.z, fmaf(q.w, q.w, 0.0f))));
#pragma unroll
                for (int h = 16; h > 0; h >>= 1) {
                    ss += __shfl_xor_sync(0xffffffff, ss, h);
                }
                if (lane == 0) {
                    nrm[warp][s] = ss;
                }
            }
            __syncthreads();
            if (a.cross_block) { // the outputs alias rows another token's block reads
                if (tid == 0) {
                    __threadfence();
                    atomicAdd(ctr, 1);
                    kg_grid_wait(ctr, NC);
                }
                __syncthreads();
            }
            if (a.write_x) {
                *xr = xs;
            }
#pragma unroll

if (tid == 0) T[blockIdx.x*16 + 2] = clock();
            for (int s = 0; s < HC; ++s) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) {
                    sum += nrm[w][s];
                }
                const float  scale = rsqrtf(sum / NE + a.eps);
                const float4 g = ((const float4 *) (a.gamma + s*NE))[tid], q = v[s];
                ((float4 *) (a.post + (t*HC + s)*NE))[tid] = q;
                ((float4 *) (a.xn   + (t*HC + s)*NE))[tid] = make_float4(q.x*scale*g.x, q.y*scale*g.y, q.z*scale*g.z, q.w*scale*g.w);
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                atomicAdd(ctr + 1, 1);
            }
        }
        if (tid == 0) {
            kg_grid_wait(ctr + 1, NC);
        }
        __syncthreads();
if (tid == 0) T[blockIdx.x*16 + 3] = clock();


        // xn was written by this kernel, but nothing read it through the texture cache before
        float4 xv[NC][4];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 * xp = (const float4 *) (a.xn + c*HC*NE + 32*b + 16*sub);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xv[c][i] = __ldg(xp + i);
            }
        }
        int buf = 0;
        for (int g = blockIdx.x; g < ngroups; g += gridDim.x) {
            const int row0 = g*RPW;
            float acc[VP];
#pragma unroll
            for (int v = 0; v < VP; ++v) {
                acc[v] = 0.0f;
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint4 q = pq;
                const float d = __half2float(pd);
                if (r + 1 < RPW) {
                    load(W + (r + 1)*rs);
                } else if (g + (int) gridDim.x < ngroups) {
                    W += wstep;
                    load(W);
                }
                const uint32_t ws[4] = {q.x, q.y, q.z, q.w};
                float s[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s[c] = 0.0f;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float f0, f1, f2, f3;
                    kg_i8x4_to_f4(ws[i], f0, f1, f2, f3);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        s[c] = fmaf(f0, xv[c][i].x, s[c]);
                        s[c] = fmaf(f1, xv[c][i].y, s[c]);
                        s[c] = fmaf(f2, xv[c][i].z, s[c]);
                        s[c] = fmaf(f3, xv[c][i].w, s[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    acc[r*NC + c] = d * s[c];
                }
            }
            int len = VP;
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                if (len > 1) {
                    const bool up = lane & o;
                    const int  h  = len >> 1;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        if (i < h) {
                            const float send = up ? acc[i] : acc[i + h];
                            const float keep = up ? acc[i + h] : acc[i];
                            acc[i] = keep + __shfl_xor_sync(0xffffffff, send, o, 32);
                        }
                    }
                    len = h;
                } else {
                    acc[0] += __shfl_xor_sync(0xffffffff, acc[0], o, 32);
                }
            }
            constexpr int SP = 32 / VP;
            if (lane % SP == 0) {
                red[buf][warp][lane / SP] = acc[0];
            }
            __syncthreads();
            if (tid < RPW*NC) {
                const int c = (uint32_t) tid % NC, row = row0 + (int) ((uint32_t) tid / NC);
                if (row < a.nrows) {
                    float u = 0.0f;
#pragma unroll
                    for (int w = 0; w < NW; ++w) {
                        u += red[buf][w][tid];
                    }
                    u *= a.scale_lo;
                    a.lo[(uint32_t) (c*(int) a.s_lo_tok + row)] = u; // small tensors, 32 bits are enough
                    if (row < a.n_silu) {
                        a.silu[(uint32_t) (c*(int) a.s_silu_tok + row)] = u / (1.0f + expf(-u));
                    }
                }
            }
            buf ^= 1;
        }
    }


if (tid == 0) T[blockIdx.x*16 + 4] = clock();
    const int ll = lane & 15, sub = lane >> 4, b = ll >> 1, hb = ll & 1, step = gridDim.x*NW;
    float pd[2];
    uint4 pq[2];
    int ie = blockIdx.x*NW + warp;
    const uint32_t qrel = 16 + 30*b + 16*hb, wstep = step*(8*34);
    const char * W = a.Wu + (uint32_t) (2*sub*NE + ie)*(8*34) + 2*b;
    const auto load = [&]() {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            pd[h] = __half2float(__ldg((const half *) (W + h*(NE*8*34))));
            pq[h] = __ldg((const uint4 *) (W + qrel + h*(NE*8*34)));
        }
    };
    load(); // the grid has at most NE warps
if (tid == 0) T[blockIdx.x*16 + 5] = clock();

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        atomicAdd(ctr + 2, 1);
        kg_grid_wait(ctr + 2, gridDim.x);
    }
    __syncthreads();
if (tid == 0) T[blockIdx.x*16 + 6] = clock();

    // One read of the silu output per block, uncached. With plain loads in every warp (480 warps, the same 2 KB of L2) the
    // phase takes 14 us longer.
    if (tid < 64*NC) {
        sx[tid >> 6][tid & 63] = kg_ar_ld_cv_f4((const float4 *) (a.silu + (uint32_t) ((tid >> 6)*(int) a.s_silu_tok)) + (tid & 63));
    }
    __syncthreads();
    float4 xv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xv[c][i] = sx[c][8*b + 4*hb + i];
        }
    }

if (tid == 0) T[blockIdx.x*16 + 7] = clock();
    const bool up = lane & 8;
    const float * xs = a.xn + (2*sub + (up ? 1 : 0))*NE + ie;
    for (; ie < NE; ie += step, xs += step) {
        const uint4 q[2] = {pq[0], pq[1]};
        const float d[2] = {pd[0], pd[1]};
        if (ie + step < NE) {
            W += wstep;
            load();
        }
        float s[2][NC];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t w[4] = {q[h].x, q[h].y, q[h].z, q[h].w};
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                s[h][c] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float f0, f1, f2, f3;
                kg_i8x4_to_f4(w[i], f0, f1, f2, f3);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s[h][c] = fmaf(f0, xv[c][i].x, s[h][c]);
                    s[h][c] = fmaf(f1, xv[c][i].y, s[h][c]);
                    s[h][c] = fmaf(f2, xv[c][i].z, s[h][c]);
                    s[h][c] = fmaf(f3, xv[c][i].w, s[h][c]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                s[h][c] *= d[h];
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float t = (up ? s[1][c] : s[0][c]) + __shfl_xor_sync(0xffffffff, up ? s[0][c] : s[1][c], 8);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                t += __shfl_xor_sync(0xffffffff, t, o);
            }
            float v = __ldg(xs + c*HC*NE) * (1.0f / (1.0f + expf(-t)));
#pragma unroll
            for (int o = 8; o < 32; o <<= 1) {
                v += __shfl_xor_sync(0xffffffff, v, o);
            }
            if (lane == 0) {
                a.pre[(uint32_t) (c*(int) a.s_pre_tok + ie)] = a.scale_pre * v;
            }
        }
    }
    __syncthreads(); if (tid == 0) T[blockIdx.x*16 + 8] = clock();
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(ctr + 3, 1) == (int) gridDim.x - 1) { // everyone is past the waits
            ctr[0] = 0;
            ctr[1] = 0;
            ctr[2] = 0;
            ctr[3] = 0;
            a.ar.ctr[0] = token;
            __threadfence();
        }
    }
}static constexpr int N = 2048, NT = 16, NC = 2;
struct dev { char * WD, * WU; float * X, * LO, * SI, * D, * Y; int * CTR, * CA; char * H, * HA; char * CW; float * CX, * CY; int nsm; bool k37; } G[2];
static void dn(int d, int i) {
    dev & g = G[d]; kg_args a = {}; a.W = g.WD + (size_t) ((i*7) % NT)*(260*8704); a.x = g.X + (i % 4)*4*8192; a.y = g.LO; a.nb = 256; a.row_stride = 8704; a.nrows = 260;
    a.s_x_tok = 8192; a.s_y_tok = 260; a.fused_out = true; a.out_scale = 0.25f; a.y_silu = g.SI; a.n_silu = 256; a.s_silu_tok = 256;
    if (g.k37) kepler_gemv_q8r_t2<16, 2, 1, 1, 2, true, false, true><<<2*g.nsm, 512>>>(a); else kepler_gemv_q8r_t2<16, 2, 1, 2, 2, false, false, true><<<2*g.nsm, 512>>>(a);
    kg_args u = {}; u.W = g.WU + (size_t) ((i*7) % NT)*(8192*272); u.x = g.SI; u.row_stride = 272; u.nrows = 8192; u.nb = 8; u.s_x_tok = 256;
    kepler_gemv_q8r_hc_pre_t2<4, 6, NC><<<N/4, 128>>>(u, a.x, g.D, N, (int64_t) N, (int64_t) 4*N, (int64_t) N, 0.25f);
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
typedef void (*site_t)(const kg_hc_site_args);
static unsigned * TT[2];
template <bool PH> static void sitex(site_t K, int d, int i, int occ) {
    dev & g = G[d]; kg_hc_site_args a = {}; a.Wd = g.WD + (size_t) ((i*7) % NT)*(260*8704); a.Wu = g.WU + (size_t) ((i*7) % NT)*(8192*272); a.x = XIN[d]; a.residual = RES[d]; a.inject = g.LO + 256; a.gamma = GAM[d];
    a.post = OUT[d]; a.xn = XN[d]; a.lo = g.LO; a.silu = g.SI; a.pre = g.D; a.s_inj = 1; a.s_inj_tok = 260; a.s_lo_tok = 260; a.s_silu_tok = 256; a.s_pre_tok = N; a.nrows = 260; a.n_silu = 256; a.write_x = true;
    a.gate_in = 1.0f; a.gate_out = 2.0f; a.eps = 1e-6f; a.scale_lo = 0.25f; a.scale_pre = 0.25f; a.ar = ara(d); if (PH) phase_site<2><<<occ*g.nsm, 512>>>(a, TT[d]); else K<<<occ*g.nsm, 512>>>(a);
}
static void site(site_t K, int d, int i, int occ) { sitex<false>(K, d, i, occ); }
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
    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMalloc(&TT[d], 4096)); }
    const char * nm[9] = {"start", "flags seen", "x summed, norms", "norm written, all", "down done", "up loaded", "all blocks down", "silu read", "up done"};
    static double sum[2][30][9]; const int n = 400;
    for (int i = 0; i < n; ++i) {
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); fill(d, i); sitex<true>(nullptr, d, i, 2); }
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); unsigned t[480]; CK(cudaMemcpy(t, TT[d], sizeof(t), cudaMemcpyDeviceToHost)); for (int b = 0; b < 30; ++b) for (int k = 0; k < 9; ++k) sum[d][b][k] += (int) (t[b*16 + k] - t[b*16]); }
    }
    for (int d = 0; d < 2; ++d) { cudaDeviceProp p; cudaGetDeviceProperties(&p, d); const double c = p.clockRate*1e-3*n; printf("%s at %d MHz: us since the start of the block\n", p.name, p.clockRate/1000);
        for (int b : {0, 1, 2, 9, 10, 15, 29}) { printf("  block %2d", b); for (int k = 1; k < 9; ++k) if (b < 2 || k > 2) printf("  %s %.1f", nm[k], sum[d][b][k]/c); printf("\n"); } }
}
