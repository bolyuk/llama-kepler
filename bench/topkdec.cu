// Exact top k of wide rows (QSA indexer above ~10k columns), result in ascending column order, ties from the lowest column.
// now = one block per row, 8 radix passes over the whole row in global memory.
// new = one block per row: every 8th column is a sample, its (k/8 + margin)-th value is a lower bound; one pass collects the columns at or
// above it in shared memory; the exact selection runs on these few. Too few or too many: status 1, the caller must use the old kernel.
// usage: topkdec [device] [columns] [rows] [k]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}
template<int BLOCK_SIZE, bool STAGED>
__global__ void k_top_k_r16_oneblock(const float * __restrict__ src, int * __restrict__ dst, int ncols, int k) {
    constexpr int warp_size = 32;
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    extern __shared__ uint32_t keys[];
    __shared__ int      wsum[nwarps][16];
    __shared__ int      wg[nwarps], wt[nwarps];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int      s_rank, s_cnt; // s_cnt: keys matching the current prefix

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const float * row_src = src + (int64_t) blockIdx.x * ncols;
    int * row_dst = dst + (int64_t) blockIdx.x * k;

    if (k >= ncols) {
        // every column is selected (QSA indexer at short context): the ascending column list, without reading src
        for (int c = tid; c < ncols; c += BLOCK_SIZE) {
            row_dst[c] = c;
        }
        return;
    }

    if (STAGED) {
        for (int c = tid; c < ncols; c += BLOCK_SIZE) {
            keys[c] = top_k_float_to_ordered(row_src[c]);
        }
    }
    if (tid == 0) {
        s_prefix = 0;
        s_mask   = 0;
        s_rank   = k;
        s_cnt    = ncols;
    }
    __syncthreads();

    for (int shift = 28; shift >= 0; shift -= 4) {
        if (s_cnt == s_rank) {
            break; // every key with the prefix is taken (e.g. k >= ncols): no need to resolve further digits
        }
        const uint32_t prefix = s_prefix;
        const uint32_t mask   = s_mask;
        int cnt[16];
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            cnt[b] = 0;
        }
        for (int c = tid; c < ncols; c += BLOCK_SIZE) {
            const uint32_t key = STAGED ? keys[c] : top_k_float_to_ordered(row_src[c]);
            if ((key & mask) == prefix) {
                const uint32_t d = (key >> shift) & 15;
#pragma unroll
                for (int b = 0; b < 16; ++b) {
                    cnt[b] += d == (uint32_t) b;
                }
            }
        }
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            int v = cnt[b];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor(v, off, warp_size);
            }
            if (lane == 0) {
                wsum[warp][b] = v;
            }
        }
        __syncthreads();
        if (warp == 0) {
            int total = 0;
            if (lane < 16) {
                for (int w = 0; w < nwarps; ++w) {
                    total += wsum[w][lane];
                }
            }
            // inclusive suffix sum over bins >= lane
            int s = total;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int v = __shfl_down(s, off, warp_size);
                if (lane + off < 16) {
                    s += v;
                }
            }
            const int rank    = s_rank;
            const int greater = s - total;
            if (lane < 16 && greater < rank && s >= rank) {
                s_prefix = prefix | ((uint32_t) lane << shift);
                s_mask   = mask | (15u << shift);
                s_rank   = rank - greater;
                s_cnt    = total;
            }
        }
        __syncthreads();
    }

    const uint32_t thr  = s_prefix;
    const uint32_t tmsk = s_mask;
    const int      rank = s_rank; // number of keys with the masked prefix thr to take (all of them after an early exit)
    int sel_before  = 0;
    int ties_before = 0;
    const uint32_t lt = (1u << lane) - 1;
    for (int tile = 0; tile < ncols; tile += BLOCK_SIZE) {
        const int c = tile + tid;
        const uint32_t key = c < ncols ? (STAGED ? keys[c] : top_k_float_to_ordered(row_src[c])) & tmsk : 0;
        const bool g = c < ncols && key >  thr;
        const bool t = c < ncols && key == thr;
        const uint32_t bg = __ballot(g);
        const uint32_t bt = __ballot(t);
        if (lane == 0) {
            wg[warp] = __popc(bg);
            wt[warp] = __popc(bt);
        }
        __syncthreads();
        int g_before = __popc(bg & lt), t_before = __popc(bt & lt), g_tile = 0, t_tile = 0;
        for (int w = 0; w < nwarps; ++w) {
            if (w < warp) {
                g_before += wg[w];
                t_before += wt[w];
            }
            g_tile += wg[w];
            t_tile += wt[w];
        }
        const int ties_left = max(0, rank - ties_before);
        if (g || (t && t_before < ties_left)) {
            row_dst[sel_before + g_before + min(t_before, ties_left)] = c;
        }
        sel_before  += g_tile + min(t_tile, ties_left);
        ties_before += t_tile;
        __syncthreads();
    }
}


struct sel_shared { int wsum[32][16]; uint32_t wor[32], wand[32]; uint32_t prefix, mask; int rank, cnt, high; };

// radix-16 select over n keys in shared memory, starting below the bits that all keys share. After at most `digits` passes
// st.prefix / st.mask describe the bin of the k-th largest key, st.rank how many of that bin are taken.
template <int BS>
static __device__ __forceinline__ void sel_smem(const uint32_t * keys, sel_shared & st, const int n, const int k, const int digits) {
    constexpr int NW = BS/32;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint32_t o = 0, a = 0xffffffffu;
    for (int c = tid; c < n; c += BS) { o |= keys[c]; a &= keys[c]; }
#pragma unroll
    for (int i = 16; i; i >>= 1) { o |= __shfl_xor((int) o, i); a &= __shfl_xor((int) a, i); }
    if (lane == 0) { st.wor[warp] = o; st.wand[warp] = a; }
    __syncthreads();
    if (tid == 0) {
        for (int w = 0; w < NW; ++w) { o |= st.wor[w]; a &= st.wand[w]; }
        const int high = 32 - __clz(o ^ a); // number of low bits that differ
        st.high = high; st.mask = high == 32 ? 0u : ~0u << high; st.prefix = a & st.mask; st.rank = k; st.cnt = n;
    }
    __syncthreads();
    int s = st.high;
    for (int dg = 0; dg < digits && s > 0; ++dg) {
        if (st.cnt == st.rank) break;
        const int w4 = min(4, s); s -= w4;
        const uint32_t prefix = st.prefix, mask = st.mask, dm = (1u << w4) - 1;
        int cnt[16];
#pragma unroll
        for (int b = 0; b < 16; ++b) cnt[b] = 0;
        for (int c = tid; c < n; c += BS) {
            const uint32_t key = keys[c];
            if ((key & mask) == prefix) { const uint32_t d = (key >> s) & dm;
#pragma unroll
                for (int b = 0; b < 16; ++b) cnt[b] += d == (uint32_t) b; }
        }
#pragma unroll
        for (int b = 0; b < 16; ++b) { int v = cnt[b];
#pragma unroll
            for (int i = 16; i; i >>= 1) v += __shfl_xor(v, i);
            if (lane == 0) st.wsum[warp][b] = v; }
        __syncthreads();
        if (warp == 0) {
            int total = 0;
            if (lane < 16) for (int w = 0; w < NW; ++w) total += st.wsum[w][lane];
            int up = total;
#pragma unroll
            for (int i = 1; i < 16; i <<= 1) { const int v = __shfl_down(up, i); if (lane + i < 16) up += v; }
            const int rank = st.rank, greater = up - total;
            if (lane < 16 && greater < rank && up >= rank) { st.prefix = prefix | ((uint32_t) lane << s); st.mask = mask | (dm << s); st.rank = rank - greater; st.cnt = total; }
        }
        __syncthreads();
    }
}

template <int BS, int PER, int STEP, int CAP, int MARGIN>
__global__ void topk_cand(const float * __restrict__ src, int * __restrict__ dst, int * __restrict__ status, int ncols, int k) {
    constexpr int NW = BS/32;
    __shared__ uint32_t keys[CAP]; __shared__ int cols[CAP]; __shared__ sel_shared st; __shared__ int wg[NW], wt[NW];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float * row = src + (size_t) blockIdx.x*ncols; int * out = dst + (size_t) blockIdx.x*k;

    // lower bound of the k-th largest value from a sample
    const int ns = min(ncols/STEP, CAP);
    for (int i = tid; i < ns; i += BS) keys[i] = top_k_float_to_ordered(row[i*STEP + ((i*5) & (STEP - 1))]);
    __syncthreads();
    sel_smem<BS>(keys, st, ns, min(ns, k/STEP + MARGIN), 5);
    const uint32_t low = st.prefix;

    // all columns at or above it, in column order
    int n = 0;
    for (int tile = 0; tile < ncols; tile += BS*PER) {
        uint32_t key[PER]; bool take[PER]; int mine = 0;
        const int c0 = tile + tid*PER;
#pragma unroll
        for (int j = 0; j < PER; ++j) { key[j] = c0 + j < ncols ? top_k_float_to_ordered(row[c0 + j]) : 0; take[j] = c0 + j < ncols && key[j] >= low; mine += take[j]; }
        int inc = mine;
#pragma unroll
        for (int i = 1; i < 32; i <<= 1) { const int v = __shfl_up(inc, i); if (lane >= i) inc += v; }
        if (lane == 31) wg[warp] = inc;
        __syncthreads();
        int pos = n + inc - mine, all = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) { const int v = wg[w]; if (w < warp) pos += v; all += v; }
#pragma unroll
        for (int j = 0; j < PER; ++j) if (take[j]) { if (pos < CAP) { keys[pos] = key[j]; cols[pos] = c0 + j; } ++pos; }
        n += all;
        __syncthreads();
    }
    if (n < k || n > CAP) { if (tid == 0) status[blockIdx.x] = n < k ? 1 : 2; return; }
    if (tid == 0) status[blockIdx.x] = -n;

    // exact selection among them
    sel_smem<BS>(keys, st, n, k, 8);
    const uint32_t thr = st.prefix, msk = st.mask; const int rank = st.rank;
    int sel = 0, ties = 0;
    for (int tile = 0; tile < n; tile += BS) {
        const int c = tile + tid; const uint32_t key = c < n ? keys[c] & msk : 0;
        const bool g = c < n && key > thr, t = c < n && key == thr;
        const uint32_t bg = __ballot(g), bt = __ballot(t), lt = (1u << lane) - 1;
        if (lane == 0) { wg[warp] = __popc(bg); wt[warp] = __popc(bt); }
        __syncthreads();
        int gb = __popc(bg & lt), tb = __popc(bt & lt), ga = 0, ta = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) { if (w < warp) { gb += wg[w]; tb += wt[w]; } ga += wg[w]; ta += wt[w]; }
        const int left = max(0, rank - ties);
        if (g || (t && tb < left)) out[sel + gb + min(tb, left)] = cols[c];
        sel += ga + min(ta, left); ties += ta;
        __syncthreads();
    }
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0, nc = argc > 2 ? atoi(argv[2]) : 24640, nr = argc > 3 ? atoi(argv[3]) : 2, k = argc > 4 ? atoi(argv[4]) : 512;
    CK(cudaSetDevice(dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev)); printf("%s: %d columns, %d rows, k %d\n", pr.name, nc, nr, k);
    float * S; int * O, * F; CK(cudaMalloc(&S, (size_t) nc*nr*4)); CK(cudaMalloc(&O, (size_t) k*nr*4)); CK(cudaMalloc(&F, nr*4));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const char * dist[] = {"smooth + noise", "many ties", "-inf tail", "all equal", "rising"};
    for (int d = 0; d < 5; ++d) {
        srand(7 + d); std::vector<float> h((size_t) nc*nr); auto r = [] { return rand()/(float) RAND_MAX; };
        for (int y = 0; y < nr; ++y) { float walk = 0; for (int x = 0; x < nc; ++x) { walk = 0.95f*walk + 0.1f*(r() - 0.5f); float v = 1.5f + walk + 0.3f*r();
            if (d == 1) v = roundf(v*16)/16; if (d == 2 && x > nc*3/4) v = -INFINITY; if (d == 3) v = 0.25f; if (d == 4) v = x*1e-3f; h[(size_t) y*nc + x] = v; } }
        std::vector<int> ref((size_t) nr*k), ix(nc);
        for (int y = 0; y < nr; ++y) { const float * p = &h[(size_t) y*nc]; std::iota(ix.begin(), ix.end(), 0);
            std::partial_sort(ix.begin(), ix.begin() + k, ix.end(), [&](int a, int b) { return p[a] != p[b] ? p[a] > p[b] : a < b; }); std::copy_n(ix.begin(), k, &ref[(size_t) y*k]); std::sort(&ref[(size_t) y*k], &ref[(size_t) y*k] + k); }
        CK(cudaMemcpy(S, h.data(), h.size()*4, cudaMemcpyHostToDevice)); printf("%s\n", dist[d]);
#define RUN(name, ...) do { CK(cudaMemset(O, 0xff, (size_t) k*nr*4)); CK(cudaMemset(F, 0, nr*4)); float best = 1e9; for (int i = 0; i < 12; ++i) { CK(cudaEventRecord(e0)); __VA_ARGS__; CK(cudaGetLastError()); \
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float t; CK(cudaEventElapsedTime(&t, e0, e1)); best = std::min(best, t); } \
        std::vector<int> o((size_t) nr*k), f(nr); CK(cudaMemcpy(o.data(), O, o.size()*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(f.data(), F, nr*4, cudaMemcpyDeviceToHost)); int bad = 0, fb = 0, mx = 0; \
        for (int y = 0; y < nr; ++y) { if (f[y] > 0) { ++fb; continue; } mx = std::max(mx, -f[y]); bad += !std::equal(&o[(size_t) y*k], &o[(size_t) y*k] + k, &ref[(size_t) y*k]); } \
        printf("  %-40s %8.4f ms  wrong rows %d  fallback %d  candidates %d\n", name, best, bad, fb, mx); fflush(stdout); } while (0)
        RUN("now", k_top_k_r16_oneblock<512, false><<<nr, 512>>>(S, O, nc, k));
#define C(BS, PER, STEP, CAP, MG) RUN("cand " #BS " per " #PER " step " #STEP " cap " #CAP " margin " #MG, topk_cand<BS, PER, STEP, CAP, MG><<<nr, BS>>>(S, O, F, nc, k))
        C(512, 4, 8, 3072, 40); C(512, 8, 8, 3072, 40); C(512, 2, 8, 3072, 40); C(256, 8, 8, 3072, 40); C(1024, 4, 8, 3072, 40); C(512, 4, 16, 3072, 30); C(512, 4, 8, 2048, 40);
    }
    return 0;
}
