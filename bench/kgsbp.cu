// Sketch-scorer micro-bench: original nibble-table kgs_score vs bit-plane kgs_score_bp<B> on random sketches with the
// production shape (K = 2048, 124160 rows per card). Reports kernel time and how many of the original kernel's
// per-block candidates the bit-plane kernel also picks (the rescore is exact, so only the candidate set matters).
// Build: see bench/moeprod.cu (same flags), output /opt/llm/tmp/kgsbp.
#include "kepler-gemv.cu"
#include <random>
#include <set>

static __global__ void k_rd(const uint4 * p, const int64_t n, float * out) {
    uint32_t a = 0;
    for (int64_t i = blockIdx.x*(int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        const uint4 u = __ldg(p + i);
        a ^= u.x ^ u.y ^ u.z ^ u.w;
    }
    if (a == 0x12345678u) out[0] = 1.f;
}

template <typename F> static float timeit(F f, int it) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    f(); cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int i = 0; i < it; ++i) f();
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    return 1000.f*ms/it;
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0, K = 2048, nrows = 124160;
    cudaSetDevice(dev);
    int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    std::mt19937 rng(1);
    std::vector<uint32_t> hb((size_t) nrows*K/32);
    for (auto & w : hb) w = rng();
    std::vector<float> hs(nrows), hx(K);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    for (auto & v : hs) v = ud(rng);
    // hidden states have a few large outlier channels: emulate them, they stress the per-group min/delta
    for (int k = 0; k < K; ++k) hx[k] = nd(rng) * (k % 97 == 0 ? 20.f : 1.f);
    uint32_t * bits; float * sc, * x, * y; int * c0, * c1;
    cudaMalloc(&bits, hb.size()*4); cudaMalloc(&sc, nrows*4); cudaMalloc(&x, K*4); cudaMalloc(&y, nrows*4);
    cudaMalloc(&c0, nsm*KGS_T*4); cudaMalloc(&c1, nsm*KGS_T*4);
    cudaMemcpy(bits, hb.data(), hb.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(sc, hs.data(), nrows*4, cudaMemcpyHostToDevice);
    cudaMemcpy(x, hx.data(), K*4, cudaMemcpyHostToDevice);
    cudaFuncSetAttribute(kgs_score, cudaFuncAttributeMaxDynamicSharedMemorySize, K*16 + KGS_NT*8);
    const uint4 * b4 = (const uint4 *) bits;
    auto run0 = [&] { kgs_score<<<nsm, KGS_NT, K*16 + KGS_NT*8>>>(b4, sc, nrows, K, x, c0, y); };
    float t0 = timeit(run0, 50);
    std::vector<int> h0(nsm*KGS_T), h1(nsm*KGS_T);
    cudaMemcpy(h0.data(), c0, h0.size()*4, cudaMemcpyDeviceToHost);
    printf("dev %d nsm %d: table %.1f us\n", dev, nsm, t0);
    auto cmp = [&](const char * name, auto f) {
        float t = timeit(f, 50);
        cudaMemcpy(h1.data(), c1, h1.size()*4, cudaMemcpyDeviceToHost);
        int hit = 0, top = 0;
        for (int b = 0; b < nsm; ++b) {
            std::set<int> s(h1.begin() + b*KGS_T, h1.begin() + (b + 1)*KGS_T);
            for (int i = 0; i < KGS_T; ++i) hit += s.count(h0[b*KGS_T + i]);
            top += s.count(h0[b*KGS_T]);
        }
        printf("  %-6s %6.1f us  cand overlap %5.1f %%  block-best kept %d/%d  %s\n", name, t, 100.f*hit/(nsm*KGS_T), top, nsm,
            cudaGetErrorString(cudaGetLastError()));
    };
    cmp("bp4", [&] { kgs_score_bp<4, 4><<<nsm, KGS_NT, KGS_NT*8>>>(b4, sc, nrows, K, x, c1, y); });
    cmp("bp5", [&] { kgs_score_bp<5, 4><<<nsm, KGS_NT, KGS_NT*8>>>(b4, sc, nrows, K, x, c1, y); });
    cmp("bp6", [&] { kgs_score_bp<6, 4><<<nsm, KGS_NT, KGS_NT*8>>>(b4, sc, nrows, K, x, c1, y); });
    cmp("bp8", [&] { kgs_score_bp<8, 2><<<nsm, KGS_NT, KGS_NT*8>>>(b4, sc, nrows, K, x, c1, y); });
    cmp("bp5r2", [&] { kgs_score_bp<5, 2><<<nsm, KGS_NT, KGS_NT*8>>>(b4, sc, nrows, K, x, c1, y); });
    cmp("bp4r2", [&] { kgs_score_bp<4, 2><<<nsm, KGS_NT, KGS_NT*8>>>(b4, sc, nrows, K, x, c1, y); });
    cmp("bp6r2", [&] { kgs_score_bp<6, 2><<<nsm, KGS_NT, KGS_NT*8>>>(b4, sc, nrows, K, x, c1, y); });
    auto rd = [&] { k_rd<<<nsm*8, 256>>>((const uint4 *) bits, (int64_t) hb.size()/4, y); };
    printf("  plain read of the bits: %.1f us\n", timeit(rd, 50));
    return 0;
}
