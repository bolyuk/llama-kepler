// AllReduce of N floats between two GPUs without P2P, through mapped pinned host memory (the scheme of
// ggml-cuda/allreduce.cu): write own part to host, flag, spin on the peer's flag, read the peer's part, add.
// 2-deep ring of buffers and arrival slots (token parity). Each device runs a CUDA graph of ITER AR kernels back to back (tokens baked in); us per AR = wall / ITER.
// Variants: vector width VB (8 / 16 bytes), blocks NB, threads NT. Also a flags-only kernel (count 0).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr int STRIDE = 16; // ints per arrival slot (64 B)

template <int VB>
__global__ void ar(const float * send, float * recv, float * hmine, const float * hother, int count,
                   int * amine, const int * aother, int token) {
    constexpr int E = VB / 4;
    // 2-deep ring by token parity: the peer can be at most one AR ahead, so it never overwrites what we still read
    hmine += (token & 1) * count; hother += (token & 1) * count;
    amine += (token & 1) * 32 * STRIDE; aother += (token & 1) * 32 * STRIDE;
    const int gt = blockIdx.x * blockDim.x + threadIdx.x, gn = gridDim.x * blockDim.x, nv = count / E;
    for (int i = gt; i < nv; i += gn) {
        if constexpr (VB == 16) ((float4 *) hmine)[i] = ((const float4 *) send)[i];
        else                    ((float2 *) hmine)[i] = ((const float2 *) send)[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int *) (amine + blockIdx.x * STRIDE) = token;
        __threadfence_system();
        while (*(const volatile int *) (aother + blockIdx.x * STRIDE) != token) { }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = gt; i < nv; i += gn) {
        if constexpr (VB == 16) {
            const float4 o = ((const float4 *) hother)[i]; const float4 m = ((const float4 *) send)[i];
            ((float4 *) recv)[i] = make_float4(m.x + o.x, m.y + o.y, m.z + o.z, m.w + o.w);
        } else {
            const float2 o = ((const float2 *) hother)[i]; const float2 m = ((const float2 *) send)[i];
            ((float2 *) recv)[i] = make_float2(m.x + o.x, m.y + o.y);
        }
    }
}

struct gdev_t { cudaStream_t s; float * send, * recv; cudaGraphExec_t ge = nullptr; };

int main(int argc, char ** argv) {
    const int N = argc > 1 ? atoi(argv[1]) : 2048, ITER = 200;
    float * hbuf[2]; int * harr[2];
    for (int d = 0; d < 2; ++d) {
        CK(cudaHostAlloc((void **) &hbuf[d], 8 * (size_t) N, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc((void **) &harr[d], 64 * 64, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(harr[d], 0, 64 * 64);
    }
    gdev_t dv[2];
    std::vector<float> h0(N), h1(N);
    for (int i = 0; i < N; ++i) { h0[i] = i * 0.5f; h1[i] = 1000.0f - i; }
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d)); CK(cudaStreamCreateWithFlags(&dv[d].s, cudaStreamNonBlocking));
        CK(cudaMalloc(&dv[d].send, 4 * N)); CK(cudaMalloc(&dv[d].recv, 4 * N));
        CK(cudaMemcpy(dv[d].send, d ? h1.data() : h0.data(), 4 * N, cudaMemcpyHostToDevice));
    }
    int token = 1;
    auto run = [&](const char * name, auto launch) {
        // capture ITER kernels per device; both graphs launched, then both synced
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(dv[d].s, cudaStreamCaptureModeRelaxed));
            for (int it = 0; it < ITER; ++it) launch(d, token + it);
            CK(cudaStreamEndCapture(dv[d].s, &g));
            if (dv[d].ge) cudaGraphExecDestroy(dv[d].ge);
            CK(cudaGraphInstantiate(&dv[d].ge, g, nullptr, nullptr, 0));
            cudaGraphDestroy(g);
        }
        double best = 1e9;
        for (int rep = 0; rep < 5; ++rep) {
            if (rep > 0) { // re-capture with fresh tokens (the graphs bake them in)
                token += ITER;
                for (int d = 0; d < 2; ++d) {
                    CK(cudaSetDevice(d)); cudaGraph_t g;
                    CK(cudaStreamBeginCapture(dv[d].s, cudaStreamCaptureModeRelaxed));
                    for (int it = 0; it < ITER; ++it) launch(d, token + it);
                    CK(cudaStreamEndCapture(dv[d].s, &g));
                    cudaGraphExecDestroy(dv[d].ge); CK(cudaGraphInstantiate(&dv[d].ge, g, nullptr, nullptr, 0)); cudaGraphDestroy(g);
                }
            }
            auto t0 = std::chrono::steady_clock::now();
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaGraphLaunch(dv[d].ge, dv[d].s)); }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(dv[d].s)); }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / ITER;
            if (rep > 0 && us < best) best = us;
        }
        token += ITER;
        std::vector<float> r0(N), r1(N);
        CK(cudaSetDevice(0)); CK(cudaMemcpy(r0.data(), dv[0].recv, 4 * N, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(1)); CK(cudaMemcpy(r1.data(), dv[1].recv, 4 * N, cudaMemcpyDeviceToHost));
        int bad = 0; for (int i = 0; i < N; ++i) { const float e = h0[i] + h1[i]; bad += r0[i] != e || r1[i] != e; }
        printf("%-28s %7.2f us/AR  %s\n", name, best, bad ? "MISMATCH" : "ok");
    };
    auto mk = [&](auto kern, int nb, int nt, int count) {
        return [=, &dv](int d, int tok) {
            kern<<<nb, nt, 0, dv[d].s>>>(dv[d].send, dv[d].recv, hbuf[d], hbuf[1 - d], count, harr[d], harr[1 - d], tok);
        };
    };
    char name[64];
    for (int vb : {8, 16}) for (int nb : {1, 2, 4, 8, 16}) for (int nt : {64, 128, 256}) {
        snprintf(name, sizeof name, "VB%d NB%d NT%d", vb, nb, nt);
        if (vb == 8) run(name, mk(ar<8>, nb, nt, N)); else run(name, mk(ar<16>, nb, nt, N));
    }
    // flags only (count 0): result check is meaningless there
    snprintf(name, sizeof name, "flags only NB1"); run(name, mk(ar<16>, 1, 32, 0));
    snprintf(name, sizeof name, "flags only NB8"); run(name, mk(ar<16>, 8, 32, 0));
    return 0;
}
