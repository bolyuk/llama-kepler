// load a (KeplerAs-edited) cubin, run kernel(unsigned*, unsigned, int) like opthr3, print ops/clk/SM + checksum
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#define CU(x) do{CUresult e=(x); if(e!=CUDA_SUCCESS){const char*s; cuGetErrorString(e,&s); printf("%s: %s\n",#x,s); exit(1);} }while(0)
int main(int argc, char **argv) {
  const char *cubin = argv[1], *kn = argv[2]; int dev = argc > 3 ? atoi(argv[3]) : 0; double per = 32;
  CU(cuInit(0)); CUdevice d; CU(cuDeviceGet(&d, dev)); CUcontext c; CU(cuCtxCreate(&c, 0, d));
  int sms; CU(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, d));
  CUmodule m; CU(cuModuleLoad(&m, cubin)); CUfunction f; CU(cuModuleGetFunction(&f, m, kn));
  const int blocks = sms * 8, thr = 256; CUdeviceptr o; CU(cuMemAlloc(&o, 4 << 22));
  unsigned seed = 0x9E3779B9u; int it = 10; void *args[] = {&o, &seed, &it};
  CU(cuLaunchKernel(f, blocks, 1, 1, thr, 1, 1, 0, 0, args, 0)); CU(cuCtxSynchronize());
  it = 4000; CUevent a, b; CU(cuEventCreate(&a, 0)); CU(cuEventCreate(&b, 0));
  CU(cuEventRecord(a, 0)); CU(cuLaunchKernel(f, blocks, 1, 1, thr, 1, 1, 0, 0, args, 0)); CU(cuEventRecord(b, 0)); CU(cuEventSynchronize(b));
  float ms; CU(cuEventElapsedTime(&ms, a, b));
  unsigned *h = (unsigned *)malloc(4 * blocks * thr); CU(cuMemcpyDtoH(h, o, 4 * blocks * thr));
  unsigned long long cs = 0; for (int i = 0; i < blocks * thr; i++) cs = cs * 31 + h[i];
  double ins = (double)blocks * thr * it * per;
  printf("dev%d %-10s %6.1f ops/clk/SM  checksum %016llx\n", dev, kn + 7, ins / (ms * 1e-3) / 875e6 / sms, cs);
  return 0;
}
