// Kepler: GPU-side cost of splitting one token's work into many CUDA graphs. T = total tiny kernels, split into G graphs
// launched back-to-back (host far ahead). Prints wall per "token" (= all G graphs) measured with events.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
__global__ void k(float * p, int n) { int i = blockIdx.x*blockDim.x + threadIdx.x; if (i < n) p[i] = p[i]*0.999f + 1.0f; }
int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0; CK(cudaSetDevice(dev));
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    float * d; CK(cudaMalloc(&d, 1 << 20));
    const int T = 1440;
    for (int G : {1, 2, 10, 40, 80, 160}) {
        const int per = T / G;
        std::vector<cudaGraphExec_t> ge(G);
        for (int g = 0; g < G; ++g) {
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < per; ++i) k<<<8, 256, 0, s>>>(d, 2048);
            CK(cudaStreamEndCapture(s, &gr)); CK(cudaGraphInstantiate(&ge[g], gr, nullptr, nullptr, 0));
        }
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        for (int g = 0; g < G; ++g) CK(cudaGraphLaunch(ge[g], s));
        CK(cudaStreamSynchronize(s));
        float best = 1e9;
        for (int r = 0; r < 5; ++r) {
            cudaEventRecord(a, s);
            for (int g = 0; g < G; ++g) cudaGraphLaunch(ge[g], s);
            cudaEventRecord(b, s); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); best = fminf(best, ms);
        }
        // plain launches for reference
        printf("dev %d: %4d kernels in %3d graphs: %.3f ms (%.2f us/kernel)\n", dev, per*G, G, best, 1000*best/(per*G));
    }
    {
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        float best = 1e9;
        for (int r = 0; r < 5; ++r) {
            cudaEventRecord(a, s);
            for (int i = 0; i < T; ++i) k<<<8, 256, 0, s>>>(d, 2048);
            cudaEventRecord(b, s); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); best = fminf(best, ms);
        }
        printf("dev %d: %4d plain launches: %.3f ms (%.2f us/kernel)\n", dev, T, best, 1000*best/T);
    }
    return 0;
}
