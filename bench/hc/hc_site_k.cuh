// kepler_hc_site_q8r with 1024 threads per block: a thread holds 8 instead of 16 weights and x values, so 3 and 4 tokens fit into 63 registers
// and the K40m runs 32 warps per SMX instead of 16. The sums are added in another order than in the 512-thread kernel
template <int NC, int MINB, int RPW = 2>
static __global__ void __launch_bounds__(1024, MINB) hc_site_k(const kg_hc_site_args a) {
    constexpr int NW = 32, HC = 4, NE = 2048, VP = kg_p2<RPW*NC>::v;
    __shared__ float  red[2][NW][VP];
    __shared__ float  nrm[16][HC];
    __shared__ float4 sx[NC][64];
    __shared__ int    zero;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int * ctr = a.ar.ctr + 3;
    const int bi = gridDim.x - 1 - blockIdx.x;
    const int token = kg_ar_dt_token(a.ar);
    {
        const int sub = tid & 3, b = tid >> 2, ngroups = a.nrows/RPW;
        constexpr uint32_t rs = 256*34;
        const uint32_t qrel = 2*256 + 30*b + 8*sub, wstep = gridDim.x*RPW*rs;
        const char * W = a.Wd + bi*RPW*rs + 2*b;
        uint2 pq; half pd;
        const auto load = [&](const char * rp) { pd = __ldg((const half *) rp); pq = __ldg((const uint2 *) (rp + qrel)); };
        load(W);
        if ((int) blockIdx.x < NC) {
            const int t = blockIdx.x, slot = token & 1, i4 = t*(NE/4) + tid; const bool on = tid < NE/4;
            float4 * xr = (float4 *) (a.x + t*NE) + tid; float4 xs, v[HC];
            if (on) { xs = *xr; ((float4 *) (a.ar.host_mine + (size_t) slot*KG_AR_DT_MAX_ELEMS))[i4] = xs; __threadfence_system(); }
            __syncthreads();
            if (tid < KG_AR_DT_FLAGS) {
                if (tid % NC == t) *(volatile int *) (a.ar.arr_mine + slot*KG_AR_DT_SLOT_INTS + tid*KG_AR_DT_FLAG_INTS) = token;
                __threadfence_system();
                const volatile int * f = (const volatile int *) (a.ar.arr_other + slot*KG_AR_DT_SLOT_INTS + tid*KG_AR_DT_FLAG_INTS);
                while (*f != token) {}
            }
            __syncthreads();
            if (on) {
                const float4 o = kg_ar_ld_cv_f4((const float4 *) (a.ar.host_other + (size_t) slot*KG_AR_DT_MAX_ELEMS) + i4);
                xs = make_float4(xs.x + o.x, xs.y + o.y, xs.z + o.z, xs.w + o.w);
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    const float  p = a.gate_out * (1.0f / (1.0f + expf(-(a.gate_in * a.inject[s*a.s_inj + t*a.s_inj_tok]))));
                    const float4 r = ((const float4 *) (a.residual + (t*HC + s)*NE))[tid];
                    const float4 q = make_float4(fmaf(xs.x, p, r.x), fmaf(xs.y, p, r.y), fmaf(xs.z, p, r.z), fmaf(xs.w, p, r.w));
                    v[s] = q;
                    float ss = fmaf(q.x, q.x, fmaf(q.y, q.y, fmaf(q.z, q.z, fmaf(q.w, q.w, 0.0f))));
#pragma unroll
                    for (int h = 16; h > 0; h >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, h);
                    if (lane == 0) nrm[warp][s] = ss;
                }
            }
            __syncthreads();
            if (tid < HC) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 16; ++w) sum += nrm[w][tid];
                nrm[0][tid] = rsqrtf(sum / NE + a.eps);
            }
            __syncthreads();
            if (a.cross_block) {
                if (tid == 0) { __threadfence(); atomicAdd(ctr, 1); kg_grid_wait(ctr, NC); }
                __syncthreads();
            }
            if (on) {
                if (a.write_x) *xr = xs;
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    const float  scale = nrm[0][s];
                    const float4 g = ((const float4 *) (a.gamma + s*NE))[tid], q = v[s];
                    ((float4 *) (a.xn   + (t*HC + s)*NE))[tid] = make_float4(q.x*scale*g.x, q.y*scale*g.y, q.z*scale*g.z, q.w*scale*g.w);
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) atomicAdd(ctr + 1, 1);
            if (on) {
#pragma unroll
                for (int s = 0; s < HC; ++s) ((float4 *) (a.post + (t*HC + s)*NE))[tid] = v[s];
            }
        }
        if (tid == 0) { kg_grid_wait(ctr + 1, NC); *(volatile int *) &zero = 0; }
        __syncthreads();
        // the address depends on a value written after the wait: ptxas treats __ldg as constant memory and may move it above the wait
        const float * xnp = a.xn + *(const volatile int *) &zero;
        float4 xv[NC][2];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 * xp = (const float4 *) (xnp + c*HC*NE + 32*b + 8*sub);
            xv[c][0] = __ldg(xp); xv[c][1] = __ldg(xp + 1);
        }
        int buf = 0;
        for (int g = bi; g < ngroups; g += gridDim.x) {
            const int row0 = g*RPW;
            float acc[VP];
#pragma unroll
            for (int v = 0; v < VP; ++v) acc[v] = 0.0f;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint2 q = pq; const float d = __half2float(pd);
                if (r + 1 < RPW) load(W + (r + 1)*rs);
                else if (g + (int) gridDim.x < ngroups) { W += wstep; load(W); }
                float s[NC], f0, f1, f2, f3;
#pragma unroll
                for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    kg_i8x4_to_f4(i ? q.y : q.x, f0, f1, f2, f3);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        s[c] = fmaf(f0, xv[c][i].x, s[c]); s[c] = fmaf(f1, xv[c][i].y, s[c]);
                        s[c] = fmaf(f2, xv[c][i].z, s[c]); s[c] = fmaf(f3, xv[c][i].w, s[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[r*NC + c] = d * s[c];
            }
            kx_reduce<VP, 32>(acc, lane);
            constexpr int SP = 32 / VP;
            if (lane % SP == 0) red[buf][warp][lane / SP] = acc[0];
            __syncthreads();
            if (tid < RPW*NC) {
                const int c = (uint32_t) tid % NC, row = row0 + (int) ((uint32_t) tid / NC);
                float u = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) u += red[buf][w][tid];
                u *= a.scale_lo;
                a.lo[(uint32_t) (c*(int) a.s_lo_tok + row)] = u;
                if (row < a.n_silu) a.silu[(uint32_t) (c*(int) a.s_silu_tok + row)] = u / (1.0f + expf(-u));
            }
            buf ^= 1;
        }
    }
    // hc_up: a warp has row ie of all four streams, a lane 8 weights of each
    const int b = lane >> 2, hb = lane & 3, step = gridDim.x*NW;
    float pd[HC]; uint2 pq[HC];
    int ie = bi*NW + warp;
    const uint32_t qrel = 16 + 30*b + 8*hb, wstep = step*(8*34);
    const char * W = a.Wu + (uint32_t) ie*(8*34) + 2*b;
    const auto load = [&]() {
#pragma unroll
        for (int h = 0; h < HC; ++h) { pd[h] = __half2float(__ldg((const half *) (W + h*(NE*8*34)))); pq[h] = __ldg((const uint2 *) (W + qrel + h*(NE*8*34))); }
    };
    load();
    __threadfence();
    __syncthreads();
    if (tid == 0) { atomicAdd(ctr + 2, 1); kg_grid_wait(ctr + 2, gridDim.x); }
    __syncthreads();
    if (tid < 64*NC) sx[tid >> 6][tid & 63] = kg_ar_ld_cv_f4((const float4 *) (a.silu + (uint32_t) ((tid >> 6)*(int) a.s_silu_tok)) + (tid & 63));
    __syncthreads();
    if (a.pre_on_silu) {
        if (tid == 0) { atomicAdd(ctr + 4, 1); kg_grid_wait(ctr + 4, gridDim.x); }
        __syncthreads();
    }
    float4 xv[NC][2];
#pragma unroll
    for (int c = 0; c < NC; ++c) { xv[c][0] = sx[c][8*b + 2*hb]; xv[c][1] = sx[c][8*b + 2*hb + 1]; }
    const bool u16 = lane & 16, u8 = lane & 8;
    const float * xs = a.xn + ((u16 ? 2 : 0) + (u8 ? 1 : 0))*NE + ie;
    for (; ie < NE; ie += step, xs += step) {
        float s[HC][NC];
        const uint2 q[HC] = {pq[0], pq[1], pq[2], pq[3]}; const float d[HC] = {pd[0], pd[1], pd[2], pd[3]};
        if (ie + step < NE) { W += wstep; load(); }
#pragma unroll
        for (int h = 0; h < HC; ++h) {
            float f0, f1, f2, f3;
#pragma unroll
            for (int c = 0; c < NC; ++c) s[h][c] = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                kg_i8x4_to_f4(i ? q[h].y : q[h].x, f0, f1, f2, f3);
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
            const float t0 = (u16 ? s[2][c] : s[0][c]) + __shfl_xor_sync(0xffffffff, u16 ? s[0][c] : s[2][c], 16);
            const float t1 = (u16 ? s[3][c] : s[1][c]) + __shfl_xor_sync(0xffffffff, u16 ? s[1][c] : s[3][c], 16);
            float t = (u8 ? t1 : t0) + __shfl_xor_sync(0xffffffff, u8 ? t0 : t1, 8);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);
            float v = __ldg(xs + c*HC*NE) * (1.0f / (1.0f + expf(-t)));
#pragma unroll
            for (int o = 8; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) a.pre[(uint32_t) (c*(int) a.s_pre_tok + ie)] = a.scale_pre * v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(ctr + 3, 1) == (int) gridDim.x - 1) {
            ctr[0] = 0; ctr[1] = 0; ctr[2] = 0; ctr[3] = 0; ctr[4] = 0;
            a.ar.ctr[0] = token;
            __threadfence();
        }
    }
}
