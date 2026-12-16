// which mappings of the peer's BAR1 can cudaHostRegister(IoMemory) take? registration only, no writes
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "gdrapi.h"
static const size_t SZ = 1 << 20;
static void tryreg(const char *what, void *p, size_t sz) {
    unsigned fl[] = {cudaHostRegisterIoMemory, cudaHostRegisterIoMemory | cudaHostRegisterMapped,
                     cudaHostRegisterIoMemory | cudaHostRegisterPortable | cudaHostRegisterMapped};
    for (unsigned f : fl) {
        cudaError_t e = cudaHostRegister(p, sz, f);
        printf("%-28s flags %2u: %s\n", what, f, cudaGetErrorString(e));
        if (e == cudaSuccess) { cudaHostUnregister(p); }
        cudaGetLastError();
    }
}
int main() {
    cudaSetDevice(1); cudaFree(0);
    void *raw; cudaMalloc(&raw, SZ + 65536); CUdeviceptr d = ((CUdeviceptr)raw + 65535) & ~(CUdeviceptr)65535;
    gdr_t g = gdr_open(); gdr_mh_t mh; void *map = nullptr;
    if (gdr_pin_buffer(g, d, SZ, 0, 0, &mh) || gdr_map(g, mh, &map, SZ)) { printf("gdr failed\n"); return 1; }
    cudaSetDevice(0); cudaFree(0);
    tryreg("gdr map (dev1 buf)", map, SZ);
    // sysfs BAR1 of dev1 (02:00.0), offset 0, 1 MiB, uncached
    int fd = open("/sys/bus/pci/devices/0000:02:00.0/resource1", O_RDWR | O_SYNC);
    if (fd < 0) { perror("open resource1"); return 0; }
    void *bar = mmap(nullptr, SZ, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (bar == MAP_FAILED) { perror("mmap resource1"); return 0; }
    tryreg("sysfs resource1 (UC)", bar, SZ);
    int fdw = open("/sys/bus/pci/devices/0000:02:00.0/resource1_wc", O_RDWR | O_SYNC);
    if (fdw >= 0) { void *bw = mmap(nullptr, SZ, PROT_READ | PROT_WRITE, MAP_SHARED, fdw, 0);
        if (bw != MAP_FAILED) tryreg("sysfs resource1_wc", bw, SZ); }
    return 0;
}
