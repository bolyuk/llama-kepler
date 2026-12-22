// shexp down [256 x 2048] q8r with the MoE tail (sum of 8 experts + gate) for 2-3 tokens: launch settings of
// kepler_gemv_q8r_narrow_t2. Question: 24 us per launch on the K40m vs 18 us on the K40c for 0.56 MB of weights.
// Build like bench/hcpre.cu. Run: CUDA_VISIBLE_DEVICES=<d> ./narrow2
#include "kepler-gemv.cu"
#include <vector>
#include <cstdio>
#include <chrono>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
template <int L, int NW, int RPW, int MINB, int NC>
static __global__ void __launch_bounds__(NW*32, MINB) narrow_et(const kg_args a) {
    constexpr int L2  = 2 * L;
    constexpr int S   = 32 / L2;
    constexpr int RPB = NW * RPW * S;
    __shared__ float sh_v[NC][RPB];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ll   = lane & (L2 - 1);
    const int subw = lane / L2;
    const int b    = ll >> 1;
    const int hb   = ll & 1;
    const int64_t qoff = 2*L + 32*b + 16*hb;

    // the tail's reads are issued first and used last: their latency overlaps with the product
    constexpr int TE = 8;
    const bool tail = a.t_dst != nullptr && threadIdx.x < RPB*NC;
    float te[TE];
    if (tail) {
        const int c0 = threadIdx.x / RPB, rw = min(blockIdx.x*RPB + threadIdx.x % RPB, a.nrows - 1);
#pragma unroll
        for (int e = 0; e < TE; ++e) te[e] = __ldg(a.t_experts + ((int64_t) c0*TE + e)*a.nrows + rw);
    }
    float4 xv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 * xp = (const float4 *) (a.x + c*a.s_x_tok + 32*b + 16*hb);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xv[c][i] = __ldg(xp + i);
        }
    }

    const int blk_row0 = blockIdx.x * RPB;
    const int rbase = blk_row0 + warp * RPW * S;
    if (rbase < a.nrows) {
#pragma unroll
        for (int it = 0; it < RPW; ++it) {
            const int row = rbase + it*S + subw;
            if (rbase + it*S >= a.nrows) {
                break; // warp-uniform
            }
            const char * rp = a.W + (int64_t) min(row, a.nrows - 1)*a.row_stride;
            const float d = __half2float(__ldg((const half *) rp + b));
            const uint4 q = __ldg((const uint4 *) (rp + qoff));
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
                float v = d * s[c];
#pragma unroll
                for (int o = 1; o < L2; o <<= 1) {
                    v += __shfl_xor_sync(0xffffffff, v, o);
                }
                if (ll == 0 && row < a.nrows) {
                    if (a.t_dst != nullptr) {
                        sh_v[c][row - blk_row0] = v;
                    } else {
                        float * y = a.y + c*a.s_y_tok;
                        if (NC == 1) {
                            kg_store(a, y, row, v);
                        } else {
                            y[row] = v;
                        }
                    }
                }
            }
        }
    }
    if (a.t_dst != nullptr) {
        __syncthreads();
        const int tid = threadIdx.x;
        if (tid < RPB * NC) {
            const int r_loc = tid % RPB;
            const int c     = tid / RPB;
            const int row   = blk_row0 + r_loc;
            if (row < a.nrows) {
                const int64_t r0 = (int64_t) c * a.t_ne;
                const float   s0 = a.t_escale != nullptr ? __ldg(a.t_escale + r0) : 1.0f;
                float sum = (te[0] * s0) * __ldg(a.t_weights + r0);
#pragma unroll
                for (int e = 1; e < TE; ++e) {
                    const int64_t r = r0 + e;
                    const float  sc = a.t_escale != nullptr ? __ldg(a.t_escale + r) : 1.0f;
                    sum = fmaf(te[e] * sc, __ldg(a.t_weights + r), sum);
                }
                a.t_dst[c * a.t_sd + row] = fmaf(sh_v[c][r_loc], __ldg(a.t_g + c), sum);
            }
        }
    }
}


static constexpr int N = 2048, NT = 16;
static std::vector<float> ref; static char * W[NT]; static float * X, * E, * WT, * G, * D, * Y;
template <typename F> static void run(const char * nm, int nc, bool tail, F f) {
    kg_args a = {}; a.x = X; a.y = Y; a.row_stride = 272; a.nrows = N; a.nb = 8; a.s_x_tok = 256; a.s_y_tok = N;
    if (tail) { a.t_experts = E; a.t_weights = WT; a.t_g = G; a.t_dst = D; a.t_ne = 8; a.t_sd = N; }
    std::vector<float> o(N*nc); a.W = W[0]; CK(cudaMemset(D, 0, 16*N)); f(a); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(o.data(), D, o.size()*4, cudaMemcpyDeviceToHost));
    if (ref.size() != o.size()) ref = o;
    int bad = 0; if (tail) for (size_t i = 0; i < o.size(); ++i) bad += o[i] != ref[i];
    double best = 1e9;
    for (int r = 0; r < 7; ++r) {
        CK(cudaDeviceSynchronize()); auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 400; ++i) { a.W = W[i % NT]; f(a); }
        CK(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/400);
    }
    printf("  NC%d %-7s %-18s %6.2f us  differ %d\n", nc, tail ? "tail" : "no tail", nm, best, bad);
}
template <int NC> static void all() {
    for (int t = 1; t >= 1; --t) {
        run("production", NC, t, [&](const kg_args & a) { constexpr int R = NC == 2 ? 2 : 4; kepler_gemv_q8r_narrow_t2<8, 4, R, NC == 2 ? 6 : 4, NC><<<N/(4*R*2), 128>>>(a); });
#define C(NW, R, M) run("NW" #NW " R" #R " M" #M, NC, t, [&](const kg_args & a) { kepler_gemv_q8r_narrow_t2<8, NW, R, M, NC><<<N/(NW*R*2), NW*32>>>(a); });
#define T(NW, R, M) if (t) run("early NW" #NW " R" #R " M" #M, NC, t, [&](const kg_args & a) { narrow_et<8, NW, R, M, NC><<<N/(NW*R*2), NW*32>>>(a); });
        T(4, 1, 8) T(4, 2, 8) T(4, 2, 6) T(4, 2, 4) T(4, 4, 6) T(4, 4, 4) T(8, 1, 4) T(8, 2, 4) T(8, 2, 2) T(2, 4, 8) T(4, 4, 5)
        C(4, 1, 8) C(4, 1, 6) C(4, 1, 4) C(4, 2, 6) C(4, 2, 4) C(4, 4, 6) C(4, 4, 4) C(8, 1, 4) C(8, 1, 3) C(8, 1, 2) C(8, 2, 3) C(8, 2, 2) C(2, 2, 8) C(2, 4, 8)
    }
}
int main() {
    std::vector<char> h(N*272); srand(1);
    for (int t = 0; t < NT; ++t) {
        for (int r = 0; r < N; ++r) { char * p = h.data() + r*272; for (int b = 0; b < 8; ++b) ((uint16_t *) p)[b] = 0x0400 + rand() % 0x1000; for (int i = 16; i < 272; ++i) p[i] = (char) (rand() % 255 - 127); }
        CK(cudaMalloc(&W[t], h.size())); CK(cudaMemcpy(W[t], h.data(), h.size(), cudaMemcpyHostToDevice));
    }
    auto mk = [](float ** p, size_t n) { std::vector<float> v(n); for (auto & x : v) x = rand()/(float) RAND_MAX; CK(cudaMalloc(p, n*4)); CK(cudaMemcpy(*p, v.data(), n*4, cudaMemcpyHostToDevice)); };
    mk(&X, 1024); mk(&E, 32*N); mk(&WT, 32); mk(&G, 4); mk(&D, 4*N); mk(&Y, 4*N);
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("%s\n", p.name);
    all<2>(); all<3>();
}
