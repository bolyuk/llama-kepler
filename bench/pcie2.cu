// PCIe rates of both cards: one direction, both at once, and one 8 MB AllReduce as in allreduce.cu, old and new order
#include <cstdio>
#include <cstdlib>
#include <chrono>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%d %s\n", __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    const size_t N = 8u << 20, C = 2u << 20; char * h[2], * a[2], * b[2]; cudaStream_t s[2], r[2];
    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaHostAlloc(&h[d], N, cudaHostAllocPortable)); CK(cudaMalloc(&a[d], N)); CK(cudaMalloc(&b[d], N)); CK(cudaStreamCreate(&s[d])); CK(cudaStreamCreate(&r[d])); }
    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); cudaDeviceProp p; cudaGetDeviceProperties(&p, d); printf("%s:", p.name);
        for (int m = 0; m < 3; ++m) { double t = now(); for (int i = 0; i < 40; ++i) { if (m != 1) CK(cudaMemcpyAsync(h[d], a[d], N, cudaMemcpyDeviceToHost, s[d])); if (m != 0) CK(cudaMemcpyAsync(b[d], h[1 - d], N, cudaMemcpyHostToDevice, r[d])); }
            CK(cudaStreamSynchronize(s[d])); CK(cudaStreamSynchronize(r[d])); t = (now() - t)/40; printf("  %s %.2f ms (%.2f GB/s each)", m == 0 ? "D2H" : m == 1 ? "H2D" : "both", t*1e3, N/t/1e9); } puts(""); }
    for (int dup = 0; dup < 2; ++dup) { cudaEvent_t ev[2][4], done[2]; for (int d = 0; d < 2; ++d) { cudaSetDevice(d); for (auto & e : ev[d]) cudaEventCreate(&e); cudaEventCreate(&done[d]); }
        double t = now(); const int R = 40;
        for (int i = 0; i < R; ++i) {
            for (int d = 0; d < 2; ++d) { cudaSetDevice(d); if (i) cudaStreamWaitEvent(s[d], done[1 - d], 0); if (i) cudaStreamWaitEvent(s[d], done[d], 0); for (int c = 0; c < 4; ++c) { CK(cudaMemcpyAsync(h[d] + c*C, a[d] + c*C, C, cudaMemcpyDeviceToHost, s[d])); cudaEventRecord(ev[d][c], s[d]); } }
            for (int d = 0; d < 2; ++d) { cudaSetDevice(d); cudaStream_t q = dup ? r[d] : s[d]; for (int c = 0; c < 4; ++c) { cudaStreamWaitEvent(q, ev[1 - d][c], 0); CK(cudaMemcpyAsync(b[d] + c*C, h[1 - d] + c*C, C, cudaMemcpyHostToDevice, q)); } if (dup) cudaStreamWaitEvent(q, ev[d][3], 0); cudaEventRecord(done[d], q); }
        }
        for (int d = 0; d < 2; ++d) { cudaSetDevice(d); cudaDeviceSynchronize(); } printf("AllReduce of 8 MB, %s: %.2f ms\n", dup ? "two streams" : "one stream", (now() - t)/R*1e3); }
}
