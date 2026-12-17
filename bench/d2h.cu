// D2H copy time of the logits rows per device (tensor split: 124160 floats per token per card), pageable vs pinned.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
int main() {
    int nd; cudaGetDeviceCount(&nd);
    for (int d = 0; d < nd; ++d) {
        cudaSetDevice(d);
        for (int nt : {1, 2, 3}) {
            const size_t n = (size_t) 124160 * nt * 4;
            void * g; cudaMalloc(&g, n);
            std::vector<char> pg(n); void * pn; cudaMallocHost(&pn, n);
            for (int mode = 0; mode < 2; ++mode) {
                void * h = mode ? pn : pg.data();
                cudaMemcpy(h, g, n, cudaMemcpyDeviceToHost);
                const int it = 50;
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < it; ++i) cudaMemcpy(h, g, n, cudaMemcpyDeviceToHost);
                auto t1 = std::chrono::steady_clock::now();
                const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / it;
                printf("dev %d  %d tok  %4zu KB  %-8s %7.1f us  %5.2f GB/s\n", d, nt, n/1024, mode ? "pinned" : "pageable", us, n/us/1e3);
            }
            cudaFree(g); cudaFreeHost(pn);
        }
    }
    return 0;
}
