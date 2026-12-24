# siterouter.cu: the site kernel for 2 tokens with the MoE router + top-8 behind it (A8), against site + router as two launches.
# python3 mksiter.py kepler-gemv.cu siteadr.cu out.cu
import sys
src=open(sys.argv[1]).read(); drv=open(sys.argv[2]).read()
a=src.index('template <int NC, int MINB>\nstatic __global__ void __launch_bounds__(512, MINB) kepler_hc_site_q8r'); e=src.index('\nbool ggml_cuda_kepler_hc_site(',a)
k=src[a:e]; k=k[:k.rindex('\n}\n')+3]
k=k.replace('kepler_hc_site_q8r(const kg_hc_site_args a) {','site_router(const kg_hc_site_args a, const kr_args r) {')
r0=src.index('kepler_router_f16_topk8_xreg_kernel('); tk=src[src.index('    const float * lg = y_tmp + warp*E;',r0):src.index('\n}\n',r0)]
i=k.rindex('    __syncthreads();\n    if (tid == 0) {\n        __threadfence();\n        if (atomicAdd(ctr + 3, 1)')
phase='''
    // phase 3: router. Half a block takes RT rows over all of K, as kepler_router_f16_topk8_xreg_kernel
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        atomicAdd(ctr + 5, 1);
        kg_grid_wait(ctr + 5, gridDim.x);
    }
    __syncthreads();
    {
        constexpr int E = 256, RT = 5, V = RT*NC, VQ = kg_p2<V>::v, SQ = 32/VQ, NU = (E + RT - 1)/RT;
        __shared__ float rr[16][VQ];
        const int half_b = tid >> 8, th = tid & 255, u = bi*2 + half_b; // bi: the blocks that finish first take the last units
        const bool gate = u == NU;
        if (u <= NU) {
            float4 x0[NC], x1[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 * xp = (const float4 *) (a.pre + (uint32_t) (c*(int) a.s_pre_tok)) + 2*th;
                x0[c] = __ldg(xp);
                x1[c] = __ldg(xp + 1);
            }
            float acc[VQ];
#pragma unroll
            for (int v = 0; v < VQ; ++v) { acc[v] = 0.0f; }
            if (gate) {
                const float4 p = __ldg(r.wsh + 2*th), q = __ldg(r.wsh + 2*th + 1);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float s = fmaf(p.x, x0[c].x, fmaf(p.y, x0[c].y, fmaf(p.z, x0[c].z, p.w*x0[c].w)));
                    acc[c] = fmaf(q.x, x1[c].x, fmaf(q.y, x1[c].y, fmaf(q.z, x1[c].z, fmaf(q.w, x1[c].w, s))));
                }
            } else {
                uint4 q[RT];
#pragma unroll
                for (int j = 0; j < RT; ++j) { q[j] = __ldg(r.W16 + (uint32_t) (min(u*RT + j, E - 1)*256 + th)); }
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                    const float w0 = kgr_h2f((uint16_t) (q[j].x & 0xFFFFu)), w1 = kgr_h2f((uint16_t) (q[j].x >> 16));
                    const float w2 = kgr_h2f((uint16_t) (q[j].y & 0xFFFFu)), w3 = kgr_h2f((uint16_t) (q[j].y >> 16));
                    const float w4 = kgr_h2f((uint16_t) (q[j].z & 0xFFFFu)), w5 = kgr_h2f((uint16_t) (q[j].z >> 16));
                    const float w6 = kgr_h2f((uint16_t) (q[j].w & 0xFFFFu)), w7 = kgr_h2f((uint16_t) (q[j].w >> 16));
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float s = fmaf(w0, x0[c].x, fmaf(w1, x0[c].y, fmaf(w2, x0[c].z, w3*x0[c].w)));
                        acc[j*NC + c] = fmaf(w4, x1[c].x, fmaf(w5, x1[c].y, fmaf(w6, x1[c].z, fmaf(w7, x1[c].w, s))));
                    }
                }
            }
            int len = VQ;
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                if (len > 1) {
                    const bool up = lane & o;
                    const int  h  = len >> 1;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        if (i < h) {
                            const float snd = up ? acc[i] : acc[i + h], keep = up ? acc[i + h] : acc[i];
                            acc[i] = keep + __shfl_xor_sync(0xffffffff, snd, o, 32);
                        }
                    }
                    len = h;
                } else {
                    acc[0] += __shfl_xor_sync(0xffffffff, acc[0], o, 32);
                }
            }
            if (lane % SQ == 0) { rr[warp][lane/SQ] = acc[0]; }
        }
        __syncthreads();
        if (u <= NU && th < V) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) { v += rr[half_b*8 + w][th]; }
            const int j = th / NC, c = th % NC;
            if (!gate) {
                if (u*RT + j < E) { r.y_tmp[c*E + u*RT + j] = v; }
            } else if (j == 0) {
                r.g_shexp[c] = 1.0f / (1.0f + expf(-v));
            }
        }
        __shared__ bool is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) { is_last = atomicAdd(ctr + 6, 1) == (int) gridDim.x - 1; }
        __syncthreads();
        if (is_last && warp < NC) {
            constexpr int TOPK = 8, UR = 1;
            const float * y_tmp = r.y_tmp; float * wout = r.wout; int32_t * ids = r.ids; const float scale_val = r.scale;
            __threadfence();
'''
k=k[:i]+phase+tk+'\n        }\n    }\n'+k[i:]
k=k.replace('            ctr[3] = 0;\n','            ctr[3] = 0;\n            ctr[5] = 0;\n            ctr[6] = 0;\n')
if len(sys.argv) > 4 and sys.argv[4] == 'early':
    ld='''                uint4 q[RT];
#pragma unroll
                for (int j = 0; j < RT; ++j) { q[j] = __ldg(r.W16 + (uint32_t) (min(u*RT + j, E - 1)*256 + th)); }
'''
    assert ld in k; k=k.replace(ld,'')
    g='                const float4 p = __ldg(r.wsh + 2*th), q = __ldg(r.wsh + 2*th + 1);\n'
    assert g in k; k=k.replace(g,'                const float4 p = *(const float4 *) &q5[0], q = *(const float4 *) &q5[1];\n').replace('kgr_h2f((uint16_t) (q[j]','kgr_h2f((uint16_t) (q5[j]')
    w='''    // phase 3: router. Half a block takes RT rows over all of K, as kepler_router_f16_topk8_xreg_kernel
'''
    k=k.replace(w,w+'''    uint4 q5[5];
    {
        const int th = tid & 255, u = bi*2 + (tid >> 8);
        const bool g = u == 52;
        const uint4 * wp = g ? (const uint4 *) r.wsh + 2*th : r.W16 + (uint32_t) (u*5*256 + th);
        const int st = g ? 1 : 256;
        if (u <= 52) {
#pragma unroll
            for (int j = 0; j < 5; ++j) { q5[j] = __ldg(wp + (g || u*5 + j < 256 ? j*st : 0)); }
        }
    }
''')
k='struct kr_args { const uint4 * W16; const float4 * wsh; float * y_tmp, * wout, * g_shexp; int32_t * ids; float scale; };\n'+k
head=drv[:drv.index('template <int NC>\nstatic __global__ void __launch_bounds__(512, 2) old_hc_site')]
tail=drv[drv.index('static constexpr int N = 2048, NT = 16, NC = 2;'):]
j=tail.index('template <typename F> static void rep3(')
tail=tail[:j]+'''static uint4 * RW[2]; static float4 * RS[2]; static float * RY[2], * RO[2], * RG[2]; static int32_t * RI[2]; static unsigned * RC[2];
static kr_args kra(int d, int i) { kr_args r = {}; r.W16 = RW[d] + (size_t) ((i*7) % NT)*256*256; r.wsh = RS[d] + ((i*7) % NT)*512; r.y_tmp = RY[d]; r.wout = RO[d]; r.g_shexp = RG[d]; r.ids = RI[d]; r.scale = 2.5f; return r; }
static void two(int d, int i) {
    site(kepler_hc_site_q8r<2, 2>, d, i, 2); const kr_args r = kra(d, i);
    kepler_router_f16_topk8_xreg_kernel<2, 1><<<65, 256>>>(r.W16, (const float4 *) G[d].D, N/4, r.y_tmp, r.wout, r.ids, r.scale, RC[d], r.wsh, r.g_shexp);
}
static void one(int d, int i) {
    dev & g = G[d]; kg_hc_site_args a = {}; a.Wd = g.WD + (size_t) ((i*7) % NT)*(260*8704); a.Wu = g.WU + (size_t) ((i*7) % NT)*(8192*272); a.x = XIN[d]; a.residual = RES[d]; a.inject = g.LO + 256; a.gamma = GAM[d];
    a.post = OUT[d]; a.xn = XN[d]; a.lo = g.LO; a.silu = g.SI; a.pre = g.D; a.s_inj = 1; a.s_inj_tok = 260; a.s_lo_tok = 260; a.s_silu_tok = 256; a.s_pre_tok = N; a.nrows = 260; a.n_silu = 256; a.write_x = true;
    a.gate_in = 1.0f; a.gate_out = 2.0f; a.eps = 1e-6f; a.scale_lo = 0.25f; a.scale_pre = 0.25f; a.ar = ara(d);
    site_router<2, 2><<<2*g.nsm, 512>>>(a, kra(d, i));
}
static void check() {
    int bad = 0;
    for (int i = 0; i < 16; ++i) for (int pass = 0; pass < 2; ++pass) {
        static float o[2][2][16], gs[2][2][2]; static int id[2][2][512];
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMemcpy(XIN[d], G[d].X + (d + i)*4096, N*NC*4, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(G[d].LO, G[d].X + 777, 4160, cudaMemcpyDeviceToDevice)); CK(cudaMemset(RI[d], 0, 2048)); }
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); if (pass) one(d, i); else two(d, i); }
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(o[pass][d], RO[d], 64, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(gs[pass][d], RG[d], 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(id[pass][d], RI[d], 2048, cudaMemcpyDeviceToHost)); }
        if (pass) { bad += memcmp(o[0], o[1], sizeof(o[0])) != 0; bad += memcmp(gs[0], gs[1], sizeof(gs[0])) != 0; bad += memcmp(id[0], id[1], sizeof(id[0])) != 0; if (i == 0) printf("  ids %d %d %d w %g %g gate %g %g\\n", id[1][0][0], id[1][0][1], id[1][0][256], o[1][0][0], o[1][0][8], gs[1][0][0], gs[1][0][1]); }
    }
    printf("  router outputs different: %d\\n", bad);
}
'''+tail[j:]
j=tail.index('    for (int r = 0; r < 3; ++r) {\n        rep3("site, before"')
tail=tail[:j]+'''    { std::vector<uint16_t> h(256*2048*NT); for (auto & v : h) v = (uint16_t) ((rand() & 1) << 15 | (0x1800 + rand() % 0x1000)); std::vector<float> s(2048*NT); for (auto & v : s) v = (rand()/(float) RAND_MAX - 0.5f)*0.1f;
      for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMalloc(&RW[d], h.size()*2)); CK(cudaMemcpy(RW[d], h.data(), h.size()*2, cudaMemcpyHostToDevice)); CK(cudaMalloc(&RS[d], s.size()*4)); CK(cudaMemcpy(RS[d], s.data(), s.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&RY[d], 8192)); CK(cudaMalloc(&RO[d], 4096)); CK(cudaMalloc(&RG[d], 256)); CK(cudaMalloc(&RI[d], 8192)); CK(cudaMalloc(&RC[d], 64)); CK(cudaMemset(RC[d], 0, 64)); } }
    check();
    for (int r = 0; r < 3; ++r) {
        rep3("site alone", [](int d, int i) { site(kepler_hc_site_q8r<2, 2>, d, i, 2); });
        rep3("site + router, two launches", two);
        rep3("site with router", one);
    }
}
'''
open(sys.argv[3],'w').write(head+k+'\n'+tail)
