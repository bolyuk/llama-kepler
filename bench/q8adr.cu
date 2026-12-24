// Persistent q8r kernels: shorter address arithmetic against the kernels before it. 2 tokens, warm and cold (bench/cold.cuh)
#include "cold.cuh"
template <int NW, int RPW, int RB, int MINB, int NC, bool PF, bool GLU, bool FUSED = false, bool GATE = GLU>
static __global__ void __launch_bounds__(NW*32, MINB) old_q8r_t2(const kg_args a) {
    if constexpr (GLU && GATE) {
        if (a.gd_w != nullptr && blockIdx.x == gridDim.x - 1) {
            kg_gate_dot_block<NC>(a);
            return;
        }
    }
    constexpr int RT = GLU ? 2 * RPW : RPW;
    constexpr int V  = RT * NC;
    constexpr int VP = kg_p2<V>::v;
    static_assert(RT % RB == 0 && VP <= 32, "");
    __shared__ float red[2][NW][VP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int sub = tid & 1;
    const int b   = tid >> 1;
    const int nb  = a.nb, nrows = a.nrows;
    const int64_t rs   = a.row_stride;
    const int64_t qoff = 2*nb + 32*b + 16*sub;

    float4 xv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 * xp = (const float4 *) (a.x + c*a.s_x_tok + 32*b + 16*sub);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xv[c][i] = __ldg(xp + i);
        }
    }

    const int ngroups = (nrows + RPW - 1) / RPW;
    const int ngrid   = (GLU && GATE && a.gd_w != nullptr) ? gridDim.x - 1 : gridDim.x;
    int buf = 0;

    uint4 pfq[RB];
    half  pfd[RB];
    auto load_rt = [&](const int row0, const int r_idx) {
#pragma unroll
        for (int j = 0; j < RB; ++j) {
            const int rt = r_idx + j;
            const char * Wp = (GLU && rt >= RPW) ? a.W2 : a.W;
            const int rr = GLU ? (rt >= RPW ? rt - RPW : rt) : rt;
            const char * rp = Wp + (int64_t) min(row0 + rr, nrows - 1)*rs;
            pfd[j] = __ldg((const half *) rp + b);
            pfq[j] = __ldg((const uint4 *) (rp + qoff));
        }
    };
    if constexpr (PF) {
        if ((int) blockIdx.x < ngroups) {
            load_rt((int) blockIdx.x * RPW, 0);
        }
    }

    for (int g = blockIdx.x; g < ngroups; g += ngrid) {
        const int row0 = g * RPW;
        float acc[VP];
#pragma unroll
        for (int v = 0; v < VP; ++v) {
            acc[v] = 0.0f;
        }

#pragma unroll
        for (int r = 0; r < RT; r += RB) {
            uint4 q[RB];
            float d[RB];
            if constexpr (PF) {
#pragma unroll
                for (int j = 0; j < RB; ++j) {
                    q[j] = pfq[j];
                    d[j] = __half2float(pfd[j]);
                }
                if (r + RB < RT) {
                    load_rt(row0, r + RB);
                } else if (g + ngrid < ngroups) {
                    load_rt((g + ngrid) * RPW, 0);
                }
            } else {
#pragma unroll
                for (int j = 0; j < RB; ++j) {
                    const int rt = r + j;
                    const char * Wp = (GLU && rt >= RPW) ? a.W2 : a.W;
                    const int rr = GLU ? (rt >= RPW ? rt - RPW : rt) : rt;
                    const char * rp = Wp + (int64_t) min(row0 + rr, nrows - 1)*rs;
                    d[j] = __half2float(__ldg((const half *) rp + b));
                    q[j] = __ldg((const uint4 *) (rp + qoff));
                }
            }
#pragma unroll
            for (int j = 0; j < RB; ++j) {
                const uint32_t ws[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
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
                    acc[(r + j)*NC + c] = d[j] * s[c];
                }
            }
        }

        int len = VP;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            if (len > 1) {
                const bool up = lane & o;
                const int h = len >> 1;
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
            const int rr = tid / NC, cc = tid % NC;
            if (row0 + rr < nrows) {
                float u = 0.0f, gv = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) {
                    u += red[buf][w][tid];
                    if constexpr (GLU) {
                        gv += red[buf][w][RPW*NC + tid];
                    }
                }
                float * y = a.y + cc*a.s_y_tok;
                if constexpr (GLU) {
                    y[row0 + rr] = kg_swiglu(gv, u);
                } else if constexpr (FUSED) {
                    kg_store(a, y, row0 + rr, u, cc);
                } else {
                    y[row0 + rr] = u;
                }
            }
        }
        buf ^= 1;
    }
}

template <int NW, int RPW, int RB, int MINB, int NC, bool PF>
static __global__ void __launch_bounds__(NW*32, MINB) old_q8r_t2_multi(const kg_multi_args a) {
    constexpr int NVAL = RPW * NC;
    constexpr int VP   = NVAL <= 8 ? 8 : NVAL <= 16 ? 16 : 32;
    static_assert(NVAL <= 32, "RPW*NC must be <= 32");
    static_assert(RPW % RB == 0, "RPW must be divisible by RB");

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int b        = warp * 16 + (lane >> 1);
    const int half_blk = lane & 1;

    float4 xv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 * xp = (const float4 *) (a.x + c*a.s_x_tok + 32*b + 16*half_blk);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xv[c][i] = __ldg(xp + i);
        }
    }

    __shared__ float red[2][NW][VP];
    const int ngroups = a.n_mats == 2 ? a.ng1 : a.ng2;
    const int ngrid   = gridDim.x;
    const int64_t rs  = a.row_stride;
    const int qoff    = 2*a.nb + 32*b + 16*half_blk;
    int buf = 0;

    uint4 pfq[RB];
    half  pfd[RB];
    auto load_rt = [&](const int g_idx, const int r0) {
        const bool is0 = g_idx < a.ng0;
        const bool is1 = !is0 && (a.n_mats == 2 || g_idx < a.ng1);
        const char * Wp = is0 ? a.W0  : (is1 ? a.W1  : a.W2);
        const int nr    = is0 ? a.nr0 : (is1 ? a.nr1 : a.nr2);
        const int rbase = (is0 ? g_idx : (is1 ? g_idx - a.ng0 : g_idx - a.ng1)) * RPW;
#pragma unroll
        for (int j = 0; j < RB; ++j) {
            const char * rp = Wp + (int64_t) min(rbase + r0 + j, nr - 1) * rs;
            pfd[j] = __ldg((const half *) rp + b);
            pfq[j] = __ldg((const uint4 *) (rp + qoff));
        }
    };
    if constexpr (PF) {
        if (blockIdx.x < ngroups) {
            load_rt(blockIdx.x, 0);
        }
    }

    for (int g = blockIdx.x; g < ngroups; g += ngrid) {
        const bool is0    = g < a.ng0;
        const bool is1    = !is0 && (a.n_mats == 2 || g < a.ng1);
        const char * Wp   = is0 ? a.W0  : (is1 ? a.W1  : a.W2);
        const int nrows   = is0 ? a.nr0 : (is1 ? a.nr1 : a.nr2);
        const int row0    = (is0 ? g : (is1 ? g - a.ng0 : g - a.ng1)) * RPW;

        float acc[VP];
#pragma unroll
        for (int v = 0; v < VP; ++v) {
            acc[v] = 0.0f;
        }

#pragma unroll
        for (int r = 0; r < RPW; r += RB) {
            uint4 q[RB];
            float d[RB];
            if constexpr (PF) {
#pragma unroll
                for (int j = 0; j < RB; ++j) {
                    q[j] = pfq[j];
                    d[j] = __half2float(pfd[j]);
                }
                if (r + RB < RPW) {
                    load_rt(g, r + RB);
                } else if (g + ngrid < ngroups) {
                    load_rt(g + ngrid, 0);
                }
            } else {
#pragma unroll
                for (int j = 0; j < RB; ++j) {
                    const char * rp = Wp + (int64_t) min(row0 + r + j, nrows - 1) * rs;
                    d[j] = __half2float(__ldg((const half *) rp + b));
                    q[j] = __ldg((const uint4 *) (rp + qoff));
                }
            }
#pragma unroll
            for (int j = 0; j < RB; ++j) {
                const uint32_t ws[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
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
                    acc[(r + j)*NC + c] = d[j] * s[c];
                }
            }
        }

        int len = VP;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            if (len > 1) {
                const bool up = lane & o;
                const int h = len >> 1;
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
            const int rr = tid / NC, cc = tid % NC;
            if (row0 + rr < nrows) {
                float u = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) {
                    u += red[buf][w][tid];
                }
                float * yp      = is0 ? a.y0  : (is1 ? a.y1  : a.y2);
                const int64_t s = is0 ? a.sy0 : (is1 ? a.sy1 : a.sy2);
                yp[cc*s + row0 + rr] = u;
            }
        }
        buf ^= 1;
    }
}


static char * W; static float * X, * Y; static std::vector<float> REF; static const size_t GAP = (size_t) 14 << 20;
template <typename A, typename F> static void rep(const char * n, int ny, bool ref, A mk, F f) {
    std::vector<float> o(ny); double e = 0, m = 0; CK(cudaMemset(Y, 0, ny*4)); f(mk(0)); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(o.data(), Y, ny*4, cudaMemcpyDeviceToHost)); if (ref) REF = o;
    for (int i = 0; i < ny; ++i) { e = fmax(e, fabs(o[i] - REF[i])); m = fmax(m, fabs(REF[i])); if (o[i] != o[i]) e = INFINITY; }
    const double w = cold_tm([&](int i) { f(mk(i)); }, 96), c = cold_time([&](int i) { f(mk(i)); });
    printf("  %-58s warm %6.2f  cold %6.2f us  err %.1e of %.1e\n", n, w, c, e, m); fflush(stdout);
}
#define BOTH(ny, mk, OLD, NEW, GRID, BLK) rep("old " #OLD " grid " #GRID, ny, true, mk, [&](decltype(mk(0)) a) { OLD<<<GRID, BLK>>>(a); }); rep("new " #NEW " grid " #GRID, ny, false, mk, [&](decltype(mk(0)) a) { NEW<<<GRID, BLK>>>(a); });
#define ONLY(ny, mk, NEW, GRID, BLK) rep("new " #NEW " grid " #GRID, ny, false, mk, [&](decltype(mk(0)) a) { NEW<<<GRID, BLK>>>(a); });
#define COMMA ,
int main() {
    srand(1); cold_init(); cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("== %s\n", p.name);
    std::vector<uint16_t> h((12*GAP + (1 << 20))/2); for (auto & v : h) v = (uint16_t) (0x1000 + rand() % 0x2000);
    CK(cudaMalloc(&W, h.size()*2)); CK(cudaMemcpy(W, h.data(), h.size()*2, cudaMemcpyHostToDevice)); CK(cudaMalloc(&X, 1 << 17)); CK(cudaMalloc(&Y, 1 << 20));
    std::vector<float> x(1 << 15); for (auto & v : x) v = rand()/(float) RAND_MAX - 0.5f; CK(cudaMemcpy(X, x.data(), 1 << 17, cudaMemcpyHostToDevice));
    auto multi = [&](int i) { kg_multi_args a = {}; a.x = X; a.row_stride = 2176; a.s_x_tok = 2048; a.nb = 64; a.n_mats = 2; a.W0 = W + (i % 12)*GAP; a.W1 = a.W0 + (size_t) 6144*2176; a.y0 = Y; a.y1 = Y + 2*6144; a.nr0 = 6144; a.nr1 = 46; a.sy0 = 6144; a.sy1 = 46; a.ng0 = 1536; a.ng1 = a.ng2 = 1536 + 12; return a; };
    for (int S = 0; S < 2; ++S) for (int nt = 2; nt <= 4; ++nt) {
        const int R0 = S ? 4096 : 6144, R1 = S ? 256 : 32, R2 = S ? 256 : 0, ny = nt*(R0 + R1 + R2);
        auto mk = [=](int i) { kg_multi_args a = {}; a.x = X; a.row_stride = 2176; a.s_x_tok = 2048; a.nb = 64; a.n_mats = S ? 3 : 2; a.W0 = W + (i % 12)*GAP; a.W1 = a.W0 + (size_t) R0*2176; a.W2 = a.W1 + (size_t) R1*2176; a.y0 = Y; a.y1 = Y + nt*R0; a.y2 = a.y1 + nt*R1;
            a.nr0 = R0; a.nr1 = R1; a.nr2 = R2; a.sy0 = R0; a.sy1 = R1; a.sy2 = R2; const int r = nt == 4 ? 8 : 4; a.ng0 = R0/r; a.ng1 = a.ng0 + R1/r; a.ng2 = a.ng1 + R2/r; return a; };
        printf(" %d + %d + %d rows, %d tokens\n", R0, R1, R2, nt);
        if (nt == 2) { BOTH(ny, mk, (old_q8r_t2_multi<4, 4, 2, 4, 2, true>), (kepler_gemv_q8r_t2_multi<4, 4, 2, 4, 2, true>), 90, 128) BOTH(ny, mk, (old_q8r_t2_multi<4, 4, 2, 4, 2, true>), (kepler_gemv_q8r_t2_multi<4, 4, 2, 4, 2, true>), 150, 128)
            ONLY(ny, mk, (kepler_gemv_q8r_t2_multi<4, 4, 2, 6, 2, true>), 90, 128) }
        if (nt == 3) { BOTH(ny, mk, (old_q8r_t2_multi<4, 4, 2, 4, 3, true>), (kepler_gemv_q8r_t2_multi<4, 4, 2, 4, 3, true>), 120, 128) ONLY(ny, mk, (kepler_gemv_q8r_t2_multi<4, 4, 2, 4, 3, true>), 60, 128) ONLY(ny, mk, (kepler_gemv_q8r_t2_multi<4, 4, 2, 6, 3, true>), 90, 128) }
        if (nt == 4) { BOTH(ny, mk, (old_q8r_t2_multi<4, 8, 2, 4, 4, false>), (kepler_gemv_q8r_t2_multi<4, 8, 2, 4, 4, false>), 60, 128) BOTH(ny, mk, (old_q8r_t2_multi<4, 8, 2, 4, 4, false>), (kepler_gemv_q8r_t2_multi<4, 8, 2, 4, 4, false>), 120, 128) }
    }
}
