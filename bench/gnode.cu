// cost per node of a CUDA graph made of N small kernels (in-order on one stream), Kepler
#include <cstdio>
#include <cuda_runtime.h>
__global__ void k_empty(float * p) { if (p == nullptr && threadIdx.x == 12345) p[0] = 1; }
__global__ void k_small(float * p) { int i = blockIdx.x*blockDim.x + threadIdx.x; p[i] = p[i]*1.0001f + 1.0f; }
int main(int argc, char ** argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0; cudaSetDevice(dev);
    float * p; cudaMalloc(&p, 1<<24); cudaMemset(p, 0, 1<<24);
    cudaStream_t s; cudaStreamCreate(&s);
    for (int mode = 0; mode < 4; ++mode) {
        const int N = 1000;
        int grid = mode == 0 ? 1 : mode == 1 ? 15 : mode == 2 ? 128 : 1024, blk = mode == 0 ? 32 : 256;
        cudaGraph_t g; cudaGraphExec_t ge;
        cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
        for (int i = 0; i < N; ++i) { if (mode == 0) k_empty<<<grid, blk, 0, s>>>(p); else k_small<<<grid, blk, 0, s>>>(p); }
        cudaStreamEndCapture(s, &g); cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);
        cudaEventRecord(a, s); for (int r = 0; r < 10; ++r) cudaGraphLaunch(ge, s); cudaEventRecord(b, s); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b);
        // same without graph
        cudaEventRecord(a, s); for (int r = 0; r < 10; ++r) for (int i = 0; i < N; ++i) { if (mode == 0) k_empty<<<grid, blk, 0, s>>>(p); else k_small<<<grid, blk, 0, s>>>(p); }
        cudaEventRecord(b, s); cudaEventSynchronize(b); float ms2; cudaEventElapsedTime(&ms2, a, b);
        printf("dev %d grid %4d x %3d: graph %.2f us/node, stream %.2f us/launch\n", dev, grid, blk, 1000*ms/(10*N), 1000*ms2/(10*N));
    }
    return 0;
}
