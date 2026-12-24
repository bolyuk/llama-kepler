// AllReduce + hc_post + rms_norm kernel: norm summed by every thread (before) or by one thread per stream (after)
#include "cold.cuh"
#include "dsv4-hc.cu"
#include <cstring>
template <int BS, int HC, int V4, int FMT>
static __global__ void __launch_bounds__(BS, 2) old_ar_norm(
        float * x, const bool write_x, const bool barrier, const float * residual, const float * post, const float * gamma,
        float * dst, float * xn, const int n_embd,
        const int64_t sr1, const int64_t sr2, const int64_t sp0, const int64_t sp1,
        const int64_t sd1, const int64_t sd2, const int64_t sn1, const int64_t sn2, const int64_t sg1,
        const float gate_in, const float gate_out, const float eps, const ggml_cuda_ar_dev_args a) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int token = kg_ar_dt_token(a);
    const int slot  = token & 1;
    float4      * xr = (float4 *) (x + (int64_t) t*n_embd);
    float       * hm = a.host_mine  + (size_t) slot*KG_AR_DT_MAX_ELEMS;
    const float * ho = a.host_other + (size_t) slot*KG_AR_DT_MAX_ELEMS;
    const int base4  = t * (n_embd / 4);
    float4 xs[V4];
#pragma unroll
    for (int k = 0; k < V4; ++k) {
        xs[k] = xr[tid + k*BS];
        kg_ar_stage4<FMT>(hm, base4 + tid + k*BS, xs[k]);
    }
    kg_ar_dt_exchange(a, token);
#pragma unroll
    for (int k = 0; k < V4; ++k) {
        const float4 o = kg_ar_recv4<FMT>(ho, base4 + tid + k*BS);
        xs[k] = make_float4(xs[k].x + o.x, xs[k].y + o.y, xs[k].z + o.z, xs[k].w + o.w);
    }

    float p[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        p[s] = gate_out * (1.0f / (1.0f + expf(-(gate_in * post[s*sp0 + t*sp1]))));
    }
    float4 v[HC][V4];
    float ss[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        ss[s] = 0.0f;
    }
#pragma unroll
    for (int k = 0; k < V4; ++k) {
        const int i4 = tid + k*BS;
        const float4 xv = xs[k];
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float4 r = ((const float4 *) (residual + s*sr1 + t*sr2))[i4];
            float4 o;
            o.x = fmaf(xv.x, p[s], r.x); o.y = fmaf(xv.y, p[s], r.y); o.z = fmaf(xv.z, p[s], r.z); o.w = fmaf(xv.w, p[s], r.w);
            v[s][k] = o;
            ss[s] = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, fmaf(o.w, o.w, ss[s]))));
        }
    }
    __shared__ float red[BS/32][HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ss[s] += __shfl_xor_sync(0xffffffff, ss[s], o);
        }
        if ((tid & 31) == 0) {
            red[tid/32][s] = ss[s];
        }
    }
    __syncthreads(); // all of this block's reads of x/residual/post are done past this point
    if (barrier) {   // the outputs alias rows another token's block reads
        kg_ar_dt_read_barrier(a);
    }
    if (write_x) {
#pragma unroll
        for (int k = 0; k < V4; ++k) {
            xr[tid + k*BS] = xs[k];
        }
    }
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < BS/32; ++w) {
            sum += red[w][s];
        }
        const float scale = rsqrtf(sum / n_embd + eps);
#pragma unroll
        for (int k = 0; k < V4; ++k) {
            const int i4 = tid + k*BS;
            const float4 g = ((const float4 *) (gamma + s*sg1))[i4];
            const float4 o = v[s][k];
            ((float4 *) (dst + s*sd1 + t*sd2))[i4] = o;
            ((float4 *) (xn + s*sn1 + t*sn2))[i4] = make_float4(o.x*scale*g.x, o.y*scale*g.y, o.z*scale*g.z, o.w*scale*g.w);
        }
    }
    kg_ar_dt_finish(a, token);
}


static constexpr int N = 2048; static float * XI[2], * RES[2], * GAM[2], * PO[2], * OUT[2], * XN[2], * HD[2]; static int * ACT[2], * HF[2]; static char * CW[2]; static float * CX[2], * CY[2];
static ggml_cuda_ar_dev_args ara(int d) { ggml_cuda_ar_dev_args a = {}; a.ctr = ACT[d]; a.host_mine = HD[d]; a.host_other = HD[1 - d]; a.arr_mine = HF[d]; a.arr_other = HF[1 - d]; return a; }
#define ARGS(d) XI[d], true, false, RES[d], PO[d], GAM[d], OUT[d], XN[d], N, (int64_t) N, (int64_t) 4*N, (int64_t) 1, (int64_t) 4, (int64_t) N, (int64_t) 4*N, (int64_t) N, (int64_t) 4*N, (int64_t) N, 1.0f, 2.0f, 1e-6f, ara(d)
static void go(bool nw, int d, int nt) { if (nw) kg_ar_hc_post_rms_norm_f32<512, 4, 1, 0><<<nt, 512>>>(ARGS(d)); else old_ar_norm<512, 4, 1, 0><<<nt, 512>>>(ARGS(d)); }
template <typename F> static double tm(F f, bool cold) {
    double best = 1e9; const int n = 300;
    for (int r = 0; r < 6; ++r) { for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); if (cold) { cold_w = CW[d]; cold_x = CX[d]; cold_y = CY[d]; cold_fill(i); } f(d); }
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/n); }
    return best;
}
int main() {
    srand(1); std::vector<float> x(N*64); for (auto & v : x) v = rand()/(float) RAND_MAX*2 - 1;
    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); for (float ** p : {&XI[d], &RES[d], &GAM[d], &PO[d], &OUT[d], &XN[d]}) { CK(cudaMalloc(p, N*64)); CK(cudaMemcpy(*p, x.data() + 100, N*64, cudaMemcpyHostToDevice)); }
        CK(cudaMalloc(&ACT[d], 256)); CK(cudaMemset(ACT[d], 0, 256)); CK(cudaHostAlloc((void **) &HD[d], 2*KG_AR_DT_MAX_ELEMS*4, cudaHostAllocMapped | cudaHostAllocPortable)); CK(cudaHostAlloc((void **) &HF[d], 4096, cudaHostAllocMapped | cudaHostAllocPortable)); memset(HF[d], 0, 4096);
        cold_init(); CW[d] = cold_w; CX[d] = cold_x; CY[d] = cold_y; }
    for (int rep = 0; rep < 2; ++rep) for (int nt = 1; nt <= 4; ++nt) {
        std::vector<float> a[2], b(N*4*nt); int bad = 0; double w[2], c[2]; const double z = tm([](int) {}, true);
        for (int v = 0; v < 2; ++v) {
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMemcpy(XI[d], x.data() + 777*(d + 1), N*4*nt, cudaMemcpyHostToDevice)); }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); go(v, d, nt); }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMemcpy(b.data(), XN[d], N*16*nt, cudaMemcpyDeviceToHost)); if (!v) a[d] = b; else bad += memcmp(a[d].data(), b.data(), N*16*nt) != 0; CK(cudaMemset(XI[d], 0, N*4*nt)); }
            w[v] = tm([&](int d) { go(v, d, nt); }, false); c[v] = tm([&](int d) { go(v, d, nt); }, true) - z;
        }
        printf("%d tokens: warm %.2f -> %.2f, cold %.2f -> %.2f us, different outputs %d\n", nt, w[0], w[1], c[0], c[1], bad); fflush(stdout);
    }
}
