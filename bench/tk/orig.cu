#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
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

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

    // Kepler: default (KG_TOPK=3) one-block radix-16 select while the row fits in shared memory (~10k columns), which
    // replaces a full CUB radix sort (~220 us on a K40 for the 2112-wide QSA indexer row at 8k context). Other values
    // for A/B: 0 -> upstream dispatch, 1 -> multi-kernel radix select for any width, 2 -> one-block bitonic sort when
    // the padded row fits in shared memory, else radix select.
    static const int kg_topk = [] { const char * e = getenv("KG_TOPK"); return e ? atoi(e) : 3; }();
    if (getenv("KG_TOPK_DEBUG")) {
        fprintf(stderr, "KG_TOPK: ncols %lld nrows %lld k %lld\n", (long long) ncols, (long long) nrows, (long long) k);
    }
    if (kg_topk == 3 && (size_t) ncols * sizeof(uint32_t) + 4096 <= ggml_cuda_info().devices[device].smpb) {
        k_top_k_r16_oneblock<512, true><<<nrows, 512, ncols * sizeof(uint32_t), stream>>>(src0_d, dst_d, ncols, k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    static const bool kg_topk_wide = [] { const char * e = getenv("KG_TOPK_WIDE"); return e == nullptr || atoi(e) != 0; }();
    if (kg_topk == 3 && kg_topk_wide && ncols <= 65536 && GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[device].cc) &&
            !turing_mma_available(ggml_cuda_info().devices[device].cc)) {
        static const bool kg_topk_sample = [] { const char * e = getenv("KG_TOPK_SAMPLE"); return e == nullptr || atoi(e) != 0; }();
        if (kg_topk_sample && ncols >= 8192 && k <= 640) {
            k_top_k_sampled<<<nrows, 512, 0, stream>>>(src0_d, dst_d, ncols, k);
        } else {
            k_top_k_r16_oneblock<512, false><<<nrows, 512, 0, stream>>>(src0_d, dst_d, ncols, k);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (kg_topk == 2 && next_power_of_2(ncols) * (sizeof(int) + sizeof(float)) <= ggml_cuda_info().devices[device].smpb) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
        return;
    }
    if (kg_topk >= 1) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * (sizeof(int) + sizeof(float)) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
