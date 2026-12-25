#pragma once
#include <cstdint>
#include <algorithm>
using std::min; using std::max;
static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}
namespace old {
// Kepler: one block per row, the row's keys staged in shared memory, radix-16 select with per-thread register
// counters (no shared-memory atomics: on cc < 5.0 they are lock loops, and the top digits of similar floats all
// hit the same bins), then an ordered compaction: the result lists the selected columns in ascending order, ties
// at the threshold filled from the lowest column - deterministic, one launch.
// STAGED = false: the row does not fit in shared memory (QSA indexer above ~45k cells), every pass reads it from global memory (L2).
template<int BLOCK_SIZE, bool STAGED>
static __device__ __forceinline__ void top_k_r16_row(const float * __restrict__ src, int * __restrict__ dst, int ncols, int k) {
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
                v += __shfl_xor_sync(0xffffffff, v, off, warp_size);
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
                const int v = __shfl_down_sync(0xffffffff, s, off, warp_size);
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
        const uint32_t bg = __ballot_sync(0xffffffff, g);
        const uint32_t bt = __ballot_sync(0xffffffff, t);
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

template<int BLOCK_SIZE, bool STAGED>
static __global__ void k_top_k_r16_oneblock(const float * __restrict__ src, int * __restrict__ dst, int ncols, int k) {
    top_k_r16_row<BLOCK_SIZE, STAGED>(src, dst, ncols, k);
}

struct top_k_select {
    int      wsum[16][16];
    uint32_t wor[16], wand[16];
    uint32_t prefix, mask; // bin of the k-th largest key
    int      rank, cnt;    // keys to take from this bin, keys in it
    int      high;         // number of low bits that are not the same in all keys
};

// radix-16 select over n keys in shared memory, starting below the bits that all keys share, at most n_digits passes
template<int BLOCK_SIZE>
static __device__ __forceinline__ void top_k_select_smem(const uint32_t * keys, top_k_select & st, const int n, const int k, const int n_digits) {
    constexpr int warp_size = 32;
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    static_assert(nwarps <= 16, "size of top_k_select");
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;

    uint32_t any = 0;
    uint32_t all = 0xffffffffu;
    for (int c = tid; c < n; c += BLOCK_SIZE) {
        any |= keys[c];
        all &= keys[c];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        any |= __shfl_xor_sync(0xffffffff, any, off, warp_size);
        all &= __shfl_xor_sync(0xffffffff, all, off, warp_size);
    }
    if (lane == 0) {
        st.wor[warp]  = any;
        st.wand[warp] = all;
    }
    __syncthreads();
    if (tid == 0) {
        for (int w = 0; w < nwarps; ++w) {
            any |= st.wor[w];
            all &= st.wand[w];
        }
        const int high = 32 - __clz(any ^ all);
        st.high   = high;
        st.mask   = high == 32 ? 0u : ~0u << high;
        st.prefix = all & st.mask;
        st.rank   = k;
        st.cnt    = n;
    }
    __syncthreads();

    int shift = st.high;
    for (int digit = 0; digit < n_digits && shift > 0; ++digit) {
        if (st.cnt == st.rank) {
            break; // the whole bin is taken
        }
        const int bits = min(4, shift);
        shift -= bits;
        const uint32_t prefix = st.prefix;
        const uint32_t mask   = st.mask;
        const uint32_t dmask  = (1u << bits) - 1;
        int cnt[16];
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            cnt[b] = 0;
        }
        for (int c = tid; c < n; c += BLOCK_SIZE) {
            const uint32_t key = keys[c];
            if ((key & mask) == prefix) {
                const uint32_t d = (key >> shift) & dmask;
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
                v += __shfl_xor_sync(0xffffffff, v, off, warp_size);
            }
            if (lane == 0) {
                st.wsum[warp][b] = v;
            }
        }
        __syncthreads();
        if (warp == 0) {
            int total = 0;
            if (lane < 16) {
                for (int w = 0; w < nwarps; ++w) {
                    total += st.wsum[w][lane];
                }
            }
            // inclusive suffix sum over bins >= lane
            int s = total;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int v = __shfl_down_sync(0xffffffff, s, off, warp_size);
                if (lane + off < 16) {
                    s += v;
                }
            }
            const int rank    = st.rank;
            const int greater = s - total;
            if (lane < 16 && greater < rank && s >= rank) {
                st.prefix = prefix | ((uint32_t) lane << shift);
                st.mask   = mask | (dmask << shift);
                st.rank   = rank - greater;
                st.cnt    = total;
            }
        }
        __syncthreads();
    }
}

// Rows that do not fit in shared memory (QSA indexer above ~40k context): one block per row. A sample of at most 2048 columns gives a value
// that is almost surely a little below the k-th largest, one pass over the row keeps the columns at or above it, and the exact selection
// runs on these ~900. Fewer than k or more than 2048 of them (many ties): the row takes the passes over global memory, so the result is
// always exact and the same as k_top_k_r16_oneblock. Benchmark: bench/topkdec.cu
static __global__ void k_top_k_sampled(const float * __restrict__ src, int * __restrict__ dst, int ncols, int k) {
    constexpr int BLOCK_SIZE = 512;
    constexpr int warp_size  = 32;
    constexpr int nwarps     = BLOCK_SIZE / warp_size;
    constexpr int CAP        = 2048;
    constexpr int PER        = 8;    // columns per thread and tile
    __shared__ uint32_t     keys[CAP];
    __shared__ int          cols[CAP];
    __shared__ top_k_select st;
    __shared__ int          wg[nwarps], wt[nwarps];

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const float * row_src = src + (int64_t) blockIdx.x * ncols;
    int * row_dst = dst + (int64_t) blockIdx.x * k;

    // lower bound: the expected rank of the k-th value in the sample plus 4 standard deviations
    const int step    = max(8, (ncols + CAP - 1) / CAP);
    const int nsample = ncols / step;
    const int expect  = k / step;
    const int srank   = min(nsample, expect + 4 * (int) ceilf(sqrtf((float) expect)) + 4);
    for (int i = tid; i < nsample; i += BLOCK_SIZE) {
        keys[i] = top_k_float_to_ordered(row_src[i * step + ((i * 5) & 7)]);
    }
    __syncthreads();
    top_k_select_smem<BLOCK_SIZE>(keys, st, nsample, srank, 5);
    const uint32_t low = st.prefix;

    // the columns at or above it, in ascending order
    int n = 0;
    for (int tile = 0; tile < ncols; tile += BLOCK_SIZE * PER) {
        const int c0 = tile + tid * PER;
        uint32_t key[PER];
        bool     take[PER];
        int      mine = 0;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            key[j]  = c0 + j < ncols ? top_k_float_to_ordered(row_src[c0 + j]) : 0;
            take[j] = c0 + j < ncols && key[j] >= low;
            mine   += take[j];
        }
        int incl = mine;
#pragma unroll
        for (int off = 1; off < warp_size; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffff, incl, off, warp_size);
            if (lane >= off) {
                incl += v;
            }
        }
        if (lane == warp_size - 1) {
            wg[warp] = incl;
        }
        __syncthreads();
        int pos = n + incl - mine;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int v = wg[w];
            if (w < warp) {
                pos += v;
            }
            n += v;
        }
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            if (take[j]) {
                if (pos < CAP) {
                    keys[pos] = key[j];
                    cols[pos] = c0 + j;
                }
                ++pos;
            }
        }
        __syncthreads();
    }
    if (n < k || n > CAP) {
        top_k_r16_row<BLOCK_SIZE, false>(src, dst, ncols, k);
        return;
    }

    top_k_select_smem<BLOCK_SIZE>(keys, st, n, k, 8);
    const uint32_t thr  = st.prefix;
    const uint32_t mask = st.mask;
    const int      rank = st.rank;
    const uint32_t lt   = (1u << lane) - 1;
    int sel_before  = 0;
    int ties_before = 0;
    for (int tile = 0; tile < n; tile += BLOCK_SIZE) {
        const int c = tile + tid;
        const uint32_t key = c < n ? keys[c] & mask : 0;
        const bool g = c < n && key >  thr;
        const bool t = c < n && key == thr;
        const uint32_t bg = __ballot_sync(0xffffffff, g);
        const uint32_t bt = __ballot_sync(0xffffffff, t);
        if (lane == 0) {
            wg[warp] = __popc(bg);
            wt[warp] = __popc(bt);
        }
        __syncthreads();
        int g_before = __popc(bg & lt), t_before = __popc(bt & lt), g_tile = 0, t_tile = 0;
#pragma unroll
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
            row_dst[sel_before + g_before + min(t_before, ties_left)] = cols[c];
        }
        sel_before  += g_tile + min(t_tile, ties_left);
        ties_before += t_tile;
        __syncthreads();
    }
}

}
namespace nw {
// the 16 counters of the lanes summed over the warp: packed in pairs (16 bits each), then 4 + 2 + 1 words change lanes and two full steps
static __device__ __forceinline__ void top_k_sum_digits(const int * cnt, int * wsum, const int lane) {
    uint32_t c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        c[i] = (uint32_t) cnt[2*i] + ((uint32_t) cnt[2*i + 1] << 16);
    }
#pragma unroll
    for (int h = 4; h > 0; h >>= 1) {
        const bool up = lane & h;
#pragma unroll
        for (int i = 0; i < h; ++i) {
            const uint32_t a = c[i], b = c[i + h];
            c[i] = (up ? b : a) + __shfl_xor_sync(0xffffffff, up ? a : b, h, 32);
        }
    }
    uint32_t v = c[0];
    v += __shfl_xor_sync(0xffffffff, v,  8, 32);
    v += __shfl_xor_sync(0xffffffff, v, 16, 32);
    if (lane < 8) {
        wsum[2*lane + 0] = v & 0xFFFF;
        wsum[2*lane + 1] = v >> 16;
    }
}

// Kepler: one block per row, the row's keys staged in shared memory, radix-16 select with per-thread register
// counters (no shared-memory atomics: on cc < 5.0 they are lock loops, and the top digits of similar floats all
// hit the same bins), then an ordered compaction: the result lists the selected columns in ascending order, ties
// at the threshold filled from the lowest column - deterministic, one launch.
// STAGED = false: the row does not fit in shared memory (QSA indexer above ~45k cells), every pass reads it from global memory (L2).
template<int BLOCK_SIZE, bool STAGED>
static __device__ __forceinline__ void top_k_r16_row(const float * __restrict__ src, int * __restrict__ dst, int ncols, int k) {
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
        top_k_sum_digits(cnt, wsum[warp], lane);
        __syncthreads();
        if (warp == 0) {
            int total = 0;
            if (lane < 16) {
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
                    total += wsum[w][lane];
                }
            }
            // inclusive suffix sum over bins >= lane
            int s = total;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int v = __shfl_down_sync(0xffffffff, s, off, warp_size);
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
        const uint32_t bg = __ballot_sync(0xffffffff, g);
        const uint32_t bt = __ballot_sync(0xffffffff, t);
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

template<int BLOCK_SIZE, bool STAGED>
static __global__ void k_top_k_r16_oneblock(const float * __restrict__ src, int * __restrict__ dst, int ncols, int k) {
    top_k_r16_row<BLOCK_SIZE, STAGED>(src, dst, ncols, k);
}

struct top_k_select {
    int      wsum[16][16];
    uint32_t wor[16], wand[16];
    uint32_t prefix, mask; // bin of the k-th largest key
    int      rank, cnt;    // keys to take from this bin, keys in it
    int      high;         // number of low bits that are not the same in all keys
};

// radix-16 select over n keys in shared memory, starting below the bits that all keys share, at most n_digits passes
template<int BLOCK_SIZE>
static __device__ __forceinline__ void top_k_select_smem(const uint32_t * keys, top_k_select & st, const int n, const int k, const int n_digits) {
    constexpr int warp_size = 32;
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    static_assert(nwarps <= 16, "size of top_k_select");
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;

    uint32_t any = 0;
    uint32_t all = 0xffffffffu;
    for (int c = tid; c < n; c += BLOCK_SIZE) {
        any |= keys[c];
        all &= keys[c];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        any |= __shfl_xor_sync(0xffffffff, any, off, warp_size);
        all &= __shfl_xor_sync(0xffffffff, all, off, warp_size);
    }
    if (lane == 0) {
        st.wor[warp]  = any;
        st.wand[warp] = all;
    }
    __syncthreads();
    if (tid == 0) {
        for (int w = 0; w < nwarps; ++w) {
            any |= st.wor[w];
            all &= st.wand[w];
        }
        const int high = 32 - __clz(any ^ all);
        st.high   = high;
        st.mask   = high == 32 ? 0u : ~0u << high;
        st.prefix = all & st.mask;
        st.rank   = k;
        st.cnt    = n;
    }
    __syncthreads();

    int shift = st.high;
    for (int digit = 0; digit < n_digits && shift > 0; ++digit) {
        if (st.cnt == st.rank) {
            break; // the whole bin is taken
        }
        const int bits = min(4, shift);
        shift -= bits;
        const uint32_t prefix = st.prefix;
        const uint32_t mask   = st.mask;
        const uint32_t dmask  = (1u << bits) - 1;
        int cnt[16];
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            cnt[b] = 0;
        }
        for (int c = tid; c < n; c += BLOCK_SIZE) {
            const uint32_t key = keys[c];
            if ((key & mask) == prefix) {
                const uint32_t d = (key >> shift) & dmask;
#pragma unroll
                for (int b = 0; b < 16; ++b) {
                    cnt[b] += d == (uint32_t) b;
                }
            }
        }
        top_k_sum_digits(cnt, st.wsum[warp], lane);
        __syncthreads();
        if (warp == 0) {
            int total = 0;
            if (lane < 16) {
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
                    total += st.wsum[w][lane];
                }
            }
            // inclusive suffix sum over bins >= lane
            int s = total;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int v = __shfl_down_sync(0xffffffff, s, off, warp_size);
                if (lane + off < 16) {
                    s += v;
                }
            }
            const int rank    = st.rank;
            const int greater = s - total;
            if (lane < 16 && greater < rank && s >= rank) {
                st.prefix = prefix | ((uint32_t) lane << shift);
                st.mask   = mask | (dmask << shift);
                st.rank   = rank - greater;
                st.cnt    = total;
            }
        }
        __syncthreads();
    }
}

// Rows that do not fit in shared memory (QSA indexer above ~40k context): one block per row. A sample of at most 2048 columns gives a value
// that is almost surely a little below the k-th largest, one pass over the row keeps the columns at or above it, and the exact selection
// runs on these ~900. Fewer than k or more than 2048 of them (many ties): the row takes the passes over global memory, so the result is
// always exact and the same as k_top_k_r16_oneblock. Benchmark: bench/topkdec.cu
static __global__ void k_top_k_sampled(const float * __restrict__ src, int * __restrict__ dst, int ncols, int k) {
    constexpr int BLOCK_SIZE = 512;
    constexpr int warp_size  = 32;
    constexpr int nwarps     = BLOCK_SIZE / warp_size;
    constexpr int CAP        = 2048;
    constexpr int PER        = 8;    // columns per thread and tile
    __shared__ uint32_t     keys[CAP];
    __shared__ int          cols[CAP];
    __shared__ top_k_select st;
    __shared__ int          wg[nwarps], wt[nwarps];

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const float * row_src = src + (int64_t) blockIdx.x * ncols;
    int * row_dst = dst + (int64_t) blockIdx.x * k;

    // lower bound: the expected rank of the k-th value in the sample plus 4 standard deviations
    const int step    = max(8, (ncols + CAP - 1) / CAP);
    const int nsample = ncols / step;
    const int expect  = k / step;
    const int srank   = min(nsample, expect + 4 * (int) ceilf(sqrtf((float) expect)) + 4);
    for (int i = tid; i < nsample; i += BLOCK_SIZE) {
        keys[i] = top_k_float_to_ordered(row_src[i * step + ((i * 5) & 7)]);
    }
    __syncthreads();
    top_k_select_smem<BLOCK_SIZE>(keys, st, nsample, srank, 5);
    const uint32_t low = st.prefix;

    // the columns at or above it, in ascending order
    int n = 0;
    for (int tile = 0; tile < ncols; tile += BLOCK_SIZE * PER) {
        const int c0 = tile + tid * PER;
        uint32_t key[PER];
        bool     take[PER];
        int      mine = 0;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            key[j]  = c0 + j < ncols ? top_k_float_to_ordered(row_src[c0 + j]) : 0;
            take[j] = c0 + j < ncols && key[j] >= low;
            mine   += take[j];
        }
        int incl = mine;
#pragma unroll
        for (int off = 1; off < warp_size; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffff, incl, off, warp_size);
            if (lane >= off) {
                incl += v;
            }
        }
        if (lane == warp_size - 1) {
            wg[warp] = incl;
        }
        __syncthreads();
        int pos = n + incl - mine;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int v = wg[w];
            if (w < warp) {
                pos += v;
            }
            n += v;
        }
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            if (take[j]) {
                if (pos < CAP) {
                    keys[pos] = key[j];
                    cols[pos] = c0 + j;
                }
                ++pos;
            }
        }
        __syncthreads();
    }
    if (n < k || n > CAP) {
        top_k_r16_row<BLOCK_SIZE, false>(src, dst, ncols, k);
        return;
    }

    top_k_select_smem<BLOCK_SIZE>(keys, st, n, k, 8);
    const uint32_t thr  = st.prefix;
    const uint32_t mask = st.mask;
    const int      rank = st.rank;
    const uint32_t lt   = (1u << lane) - 1;
    int sel_before  = 0;
    int ties_before = 0;
    for (int tile = 0; tile < n; tile += BLOCK_SIZE) {
        const int c = tile + tid;
        const uint32_t key = c < n ? keys[c] & mask : 0;
        const bool g = c < n && key >  thr;
        const bool t = c < n && key == thr;
        const uint32_t bg = __ballot_sync(0xffffffff, g);
        const uint32_t bt = __ballot_sync(0xffffffff, t);
        if (lane == 0) {
            wg[warp] = __popc(bg);
            wt[warp] = __popc(bt);
        }
        __syncthreads();
        int g_before = __popc(bg & lt), t_before = __popc(bt & lt), g_tile = 0, t_tile = 0;
#pragma unroll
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
            row_dst[sel_before + g_before + min(t_before, ties_left)] = cols[c];
        }
        sel_before  += g_tile + min(t_tile, ties_left);
        ties_before += t_tile;
        __syncthreads();
    }
}

}
