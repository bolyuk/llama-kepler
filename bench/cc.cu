#include <cstdio>
#include <cuda_runtime.h>
int main(){cudaDeviceProp p; cudaGetDeviceProperties(&p,0); printf("%s cc=%d.%d SMs=%d clk=%dkHz memclk=%dkHz bus=%dbit L2=%dKB smem/blk=%zu optin=%zu regs/blk=%d\n",p.name,p.major,p.minor,p.multiProcessorCount,p.clockRate,p.memoryClockRate,p.memoryBusWidth,p.l2CacheSize/1024,p.sharedMemPerBlock,p.sharedMemPerBlockOptin,p.regsPerBlock);}
