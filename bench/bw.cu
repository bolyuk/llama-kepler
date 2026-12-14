#include <cstdio>
#include <cuda_runtime.h>
__global__ void rd(const float4* __restrict__ p, size_t n, float* out){
  float4 a=make_float4(0,0,0,0);
  for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x){float4 v=__ldg(p+i);a.x+=v.x;a.y+=v.y;a.z+=v.z;a.w+=v.w;}
  if(a.x+a.y+a.z+a.w==123.f) out[0]=a.x;
}
int main(){size_t bytes=1ull<<30; float4*p; float*o; cudaMalloc(&p,bytes); cudaMalloc(&o,4); cudaMemset(p,0,bytes);
 size_t n=bytes/16; cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e);
 int cfg[][2]={{15*8,256},{15*16,256},{15*32,256},{15*16,512},{15*64,128},{15*128,256}};
 for(auto&c:cfg){ rd<<<c[0],c[1]>>>(p,n,o); cudaEventRecord(s); for(int r=0;r<10;r++) rd<<<c[0],c[1]>>>(p,n,o); cudaEventRecord(e); cudaEventSynchronize(e); float ms; cudaEventElapsedTime(&ms,s,e); printf("grid %5d x %3d: %.1f GB/s\n",c[0],c[1],10*bytes/ms/1e6);}
 float ms; cudaEventRecord(s); for(int r=0;r<10;r++) cudaMemcpy(o-0+0,o,0,cudaMemcpyDeviceToDevice); void*q; cudaMalloc(&q,bytes); cudaEventRecord(s); for(int r=0;r<5;r++) cudaMemcpy(q,p,bytes,cudaMemcpyDeviceToDevice); cudaEventRecord(e); cudaEventSynchronize(e); cudaEventElapsedTime(&ms,s,e); printf("D2D memcpy: %.1f GB/s (read+write)\n",2*5*bytes/ms/1e6);}
