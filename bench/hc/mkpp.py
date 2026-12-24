# prefill shape of hc_post + rms_norm*gamma: separate kernels (today) against one kernel; kernels copied from dsv4-hc.cu
import re
S='/tmp/lk-src/ggml/src/ggml-cuda/dsv4-hc.cu'
L=open(S).read().split('\n')
def grab(a,b): return '\n'.join(L[a-1:b])
src=open(S).read()
def cut(name):
    i=src.index(name); i=src.rindex('template',0,i); j=src.index('\n}\n',i)+3
    return src[i:j]
k=[cut('kepler_hc_post_batch_f32('),cut('dsv4_hc_post_rms_norm_f32('),cut('dsv4_hc_post_rms_norm_split_f32(')]
open('/tmp/lk-work/moe2/pppost.cu','w').write(r'''
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <algorithm>
#define CK(x) do { cudaError_t e = (x); if (e) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
'''+'\n'.join(k)+r'''
// rms_norm_f32<float, 512, 1, true, true>: one block per row
template <int BS>
static __global__ void norm1(const float * x, const float * gamma, float * dst, const int n_embd, const float eps) {
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float4 v = ((const float4 *) (x + ((size_t) t*4 + s)*n_embd))[tid];
    float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w*v.w)));
    __shared__ float red[BS/32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { ss += __shfl_xor_sync(0xffffffff, ss, o); }
    if ((tid & 31) == 0) { red[tid/32] = ss; }
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < BS/32; ++w) { sum += red[w]; }
    const float scale = rsqrtf(sum / n_embd + eps);
    const float4 g = ((const float4 *) (gamma + s*n_embd))[tid];
    ((float4 *) (dst + ((size_t) t*4 + s)*n_embd))[tid] = make_float4(v.x*scale*g.x, v.y*scale*g.y, v.z*scale*g.z, v.w*scale*g.w);
}
int main() {
    const int N = 2048, H = 4;
    for (int dev = 0; dev < 2; ++dev) {
        CK(cudaSetDevice(dev));
        for (int T : { 64, 256, 1024 }) {
            const size_t R = (size_t) N*H*T;
            float * x, * res, * res0, * po, * ga, * xn;
            CK(cudaMalloc(&x, N*T*4)); CK(cudaMalloc(&res, R*4)); CK(cudaMalloc(&res0, R*4)); CK(cudaMalloc(&po, H*T*4)); CK(cudaMalloc(&ga, N*H*4)); CK(cudaMalloc(&xn, R*4));
            std::vector<float> h(R); for (auto & v : h) v = (rand() % 2001 - 1000) / 777.0f;
            CK(cudaMemcpy(x, h.data(), N*T*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(po, h.data() + 5, H*T*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ga, h.data() + 99, N*H*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(res0, h.data(), R*4, cudaMemcpyHostToDevice));
            const float gi = 0.7f, go = 1.3f, eps = 1e-6f;
            std::vector<float> d0(R), n0(R), d1(R), n1(R);
            const char * nm[] = { "post", "norm", "post+norm", "one block/token", "split 512" , "split 256" };
            for (int v = 0; v < 6; ++v) {
                std::vector<double> ms;
                cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
                for (int r = 0; r < 12; ++r) {
                    CK(cudaMemcpy(res, res0, R*4, cudaMemcpyDeviceToDevice)); CK(cudaDeviceSynchronize());
                    if (v == 1) { kepler_hc_post_batch_f32<128, 4, true><<<dim3(4, T), 128>>>(x, res, po, res, N, N, N*H, 1, H, N, N*H, gi, go); }
                    cudaEventRecord(a);
                    if (v == 0 || v == 2) kepler_hc_post_batch_f32<128, 4, true><<<dim3(4, T), 128>>>(x, res, po, res, N, N, N*H, 1, H, N, N*H, gi, go);
                    if (v == 1 || v == 2) norm1<512><<<dim3(4, T), 512>>>(res, ga, xn, N, eps);
                    if (v == 3) dsv4_hc_post_rms_norm_f32<512, 4, 1><<<T, 512>>>(x, res, po, ga, res, xn, N, N, N, N*H, 1, H, N, N*H, N, N*H, N, gi, go, eps);
                    if (v == 4) dsv4_hc_post_rms_norm_split_f32<512, 1><<<T*H, 512>>>(x, res, po, ga, res, xn, N, H, N, N, N*H, 1, H, N, N*H, N, N*H, N, gi, go, eps);
                    if (v == 5) dsv4_hc_post_rms_norm_split_f32<256, 2><<<T*H, 256>>>(x, res, po, ga, res, xn, N, H, N, N, N*H, 1, H, N, N*H, N, N*H, N, gi, go, eps);
                    cudaEventRecord(b); CK(cudaEventSynchronize(b)); float m; cudaEventElapsedTime(&m, a, b); ms.push_back(m);
                }
                std::sort(ms.begin(), ms.end());
                double e = 0;
                if (v >= 2) {
                    CK(cudaMemcpy(d1.data(), res, R*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(n1.data(), xn, R*4, cudaMemcpyDeviceToHost));
                    if (v == 2) { d0 = d1; n0 = n1; }
                    for (size_t i = 0; i < R; ++i) e = std::max({ e, (double) fabsf(d1[i]-d0[i]), (double) fabsf(n1[i]-n0[i]) });
                }
                printf("dev%d T%-5d %-16s %.3f ms  maxdiff %.2e\n", dev, T, nm[v], ms[ms.size()/2], e);
            }
            for (float * p : { x, res, res0, po, ga, xn }) cudaFree(p);
        }
    }
}
''')
