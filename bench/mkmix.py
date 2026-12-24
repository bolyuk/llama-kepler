# decode variants inside the production kernels, selected with -DMIX=n (bench/mix.cu)
#  q8r:    1 = byte 3 through I2F, 2 = bytes 2,3, 3 = all four
#  iq4_xs: 1 = 2 of 8 through I2F.U8, 2 = 4 of 8, 3 = cubic polynomial for 4 of 8, 4 = polynomial for all 8
#  q4_K/q5_K: 1 = 1 of 4 through I2F.U8, 2 = 2 of 4
s=open('/tmp/lk-src/ggml/src/ggml-cuda/kepler-gemv.cu').read()
def rep(a,b):
    global s; assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
s="#ifndef MIX\n#define MIX 0\n#endif\n// bfe + cvt in one asm: ptxas turns it into a single I2F.F32.U8 R, R.Bk; from C it adds a PRMT or BFE\n#define KG_U8F(t, k) kg_cvt8<k>(t)\n#define KG_S8F(t, k) kg_cvt8s<k>(t)\n#include <cstdint>\ntemplate <int K> static __device__ __forceinline__ float kg_cvt8(const uint32_t w) { float f; asm(\"{ .reg .u32 t; bfe.u32 t, %1, %2, 8; cvt.rn.f32.u32 %0, t; }\" : \"=f\"(f) : \"r\"(w), \"n\"(8*K)); return f; }\ntemplate <int K> static __device__ __forceinline__ float kg_cvt8s(const uint32_t w) { float f; asm(\"{ .reg .s32 t; bfe.s32 t, %1, %2, 8; cvt.rn.f32.s32 %0, t; }\" : \"=f\"(f) : \"r\"(w), \"n\"(8*K)); return f; }\n"+s
rep("    f2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f;\n    f3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f;\n",
"""    f2 = MIX >= 2 && MIX != 5 ? KG_S8F(w, 2) : __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f;
    f3 = MIX >= 1 ? KG_S8F(w, 3) : __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f;
    if (MIX == 3) { f0 = KG_S8F(w, 0); f1 = KG_S8F(w, 1); }
""")
# sums of x: iq4_xs s0 = 32896 * (prmt part) + 128 * (i2f part)
rep("    x.s0 = F ? a[0] : 32896.0f*a[0]; x.s1 = a[1];\n","""    x.s0 = F ? a[0] : 32896.0f*a[0]; x.s1 = a[1];
    if (F == 0 && MIX) { float sp = 0.0f, si = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float4 p = x.v[i], q = x.v[4 + i];
            if (MIX == 1) { sp += p.x + q.x + p.y + p.z + q.z + p.w; si += q.y + q.w; }
            if (MIX == 2) { sp += p.x + q.x + p.z + q.z; si += p.y + q.y + p.w + q.w; }
            if (MIX == 3) { sp += p.x + q.x + p.y + q.y; } }
        x.s0 = 32896.0f*sp + 128.0f*si; }
    if (F && MIX) { float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { p0 += x.v[i].x + x.v[i].y + (MIX == 1 ? x.v[i].z : 0.0f); p1 += x.v[4 + i].x + x.v[4 + i].y + (MIX == 1 ? x.v[4 + i].z : 0.0f); }
        x.p0 = 0.5f*p0; x.p1 = 0.5f*p1; }
""")
rep("struct kx_x { float4 v[8]; float s0, s1; };","struct kx_x { float4 v[8]; float s0, s1, p0, p1; };\n#define KX_P(u) fmaf(fmaf(fmaf(PC3, (u), PC2), (u), PC1), (u), PC0)")
a=s.index("            uint32_t t0, t1; kx_iq4nl(qq[i], t0, t1); const float4 p = x.v[i], q = x.v[4 + i];"); b=s.index("        }\n",a)
old=s[a:b]
new="""            const float4 p = x.v[i], q = x.v[4 + i];
            if (MIX == 4) {
                const uint32_t tl = qq[i] & 0x0F0F0F0Fu, th = (qq[i] >> 4) & 0x0F0F0F0Fu;
                sp = fmaf(KX_P(KG_NIB2F(tl, 0)), p.x, sp); sp = fmaf(KX_P(KG_NIB2F(th, 0)), q.x, sp); sp = fmaf(KX_P(KG_NIB2F(tl, 1)), p.y, sp); sp = fmaf(KX_P(KG_NIB2F(th, 1)), q.y, sp);
                sp = fmaf(KX_P(KG_NIB2F(tl, 2)), p.z, sp); sp = fmaf(KX_P(KG_NIB2F(th, 2)), q.z, sp); sp = fmaf(KX_P(KG_NIB2F(tl, 3)), p.w, sp); sp = fmaf(KX_P(KG_NIB2F(th, 3)), q.w, sp);
                continue;
            }
            uint32_t t0, t1;
            if (MIX == 3) {
                const uint32_t w0 = qq[i], k = w0 & 0x77777777u, sel = ((w0 >> 1) & 0x44444444u) + 0x32103210u, tl = w0 & 0x0F0F0F0Fu, th = (w0 >> 4) & 0x0F0F0F0Fu;
                t0 = kx_prmt(kx_prmt(KG_IQ4NL_B0, KG_IQ4NL_B1, k),  kx_prmt(KG_IQ4NL_B2, KG_IQ4NL_B3, k),  sel);
                sum = fmaf(KG_B2F16(t0, 0), p.x, sum); sum = fmaf(KG_B2F16(t0, 1), q.x, sum); sum = fmaf(KG_B2F16(t0, 2), p.y, sum); sum = fmaf(KG_B2F16(t0, 3), q.y, sum);
                sp = fmaf(KX_P(KG_NIB2F(tl, 2)), p.z, sp); sp = fmaf(KX_P(KG_NIB2F(th, 2)), q.z, sp); sp = fmaf(KX_P(KG_NIB2F(tl, 3)), p.w, sp); sp = fmaf(KX_P(KG_NIB2F(th, 3)), q.w, sp);
                continue;
            }
            kx_iq4nl(qq[i], t0, t1);
            sum = fmaf(KG_B2F16(t0, 0), p.x, sum); sum = fmaf(KG_B2F16(t0, 1), q.x, sum);
            if (MIX == 2) sp = fmaf(KG_U8F(t0, 2), p.y, sp); else sum = fmaf(KG_B2F16(t0, 2), p.y, sum);
            if (MIX) sp = fmaf(KG_U8F(t0, 3), q.y, sp); else sum = fmaf(KG_B2F16(t0, 3), q.y, sum);
            sum = fmaf(KG_B2F16(t1, 0), p.z, sum); sum = fmaf(KG_B2F16(t1, 1), q.z, sum);
            if (MIX == 2) sp = fmaf(KG_U8F(t1, 2), p.w, sp); else sum = fmaf(KG_B2F16(t1, 2), p.w, sum);
            if (MIX) sp = fmaf(KG_U8F(t1, 3), q.w, sp); else sum = fmaf(KG_B2F16(t1, 3), q.w, sum);
"""
s=s[:a]+new+s[b:]
i=s.index("__forceinline__ float kx_dot("); j=s.index("        float sum = 0.0f;\n",i); s=s[:j]+"        float sum = 0.0f, sp = 0.0f;\n"+s[j+len("        float sum = 0.0f;\n"):]
rep("* fmaf(65536.0f, sum, -x.s0);\n    }\n    const uint32_t qq[4] = {w.q.x","* (MIX == 4 ? sp : MIX ? fmaf(65536.0f, sum, sp - x.s0) : fmaf(65536.0f, sum, -x.s0));\n    }\n    float il = 0.0f, ih = 0.0f;\n    const uint32_t qq[4] = {w.q.x")
a=s.index("        al = fmaf(KG_NIB2F(tl, 0), a.x, al);",i); b=s.index("    }\n",a)
s=s[:a]+"""        al = fmaf(KG_NIB2F(tl, 0), a.x, al); al = fmaf(KG_NIB2F(tl, 1), a.y, al);
        if (MIX == 2) il = fmaf(KG_U8F(tl, 2), a.z, il); else al = fmaf(KG_NIB2F(tl, 2), a.z, al);
        if (MIX) il = fmaf(KG_U8F(tl, 3), a.w, il); else al = fmaf(KG_NIB2F(tl, 3), a.w, al);
        ah = fmaf(KG_NIB2F(th, 0), c.x, ah); ah = fmaf(KG_NIB2F(th, 1), c.y, ah);
        if (MIX == 2) ih = fmaf(KG_U8F(th, 2), c.z, ih); else ah = fmaf(KG_NIB2F(th, 2), c.z, ah);
        if (MIX) ih = fmaf(KG_U8F(th, 3), c.w, ih); else ah = fmaf(KG_NIB2F(th, 3), c.w, ah);
"""+s[b:]
k=s.index("    return fmaf(d*256.0f, fmaf(scl, al - 0.5f*x.s0",i); e=s.index("\n",k)
s=s[:k]+"    if (MIX) return fmaf(d, fmaf(scl, fmaf(256.0f, al - x.p0, il), sch*fmaf(256.0f, ah - x.p1, ih)), -dm*fmaf(ml, x.s0, mh*x.s1));\n"+s[k:]
a=s.index("            kx_iq4nl(qq[i], t0, t1);")
s=s[:a]+'''            if (MIX >= 5) {
                kx_iq4nl(qq[i], t0, t1);
                constexpr int M = MIX == 5 ? 0xB8 : MIX == 6 ? 0xEE : 0xFF; // which of the 8 go through I2F
                const float xs[8] = { p.x, q.x, p.y, q.y, p.z, q.z, p.w, q.w };
#define KX_ONE(j, t, k) if (M >> (j) & 1) sp = fmaf(MIX == 7 ? KG_S8F(t, k) : KG_U8F(t, k), xs[j], sp); else sum = fmaf(KG_B2F16(t, k), xs[j], sum);
                KX_ONE(0, t0, 0) KX_ONE(1, t0, 1) KX_ONE(2, t0, 2) KX_ONE(3, t0, 3) KX_ONE(4, t1, 0) KX_ONE(5, t1, 1) KX_ONE(6, t1, 2) KX_ONE(7, t1, 3)
                continue;
            }
'''+s[a:]
rep("            if (MIX == 3) { sp += p.x + q.x + p.y + q.y; } }","            if (MIX == 3) { sp += p.x + q.x + p.y + q.y; }\n            if (MIX == 5) { sp += p.x + q.x + p.y + q.z; si += q.y + p.z + p.w + q.w; }\n            if (MIX == 6) { sp += p.x + p.z; si += q.x + p.y + q.y + q.z + p.w + q.w; } }")
rep("(MIX == 4 ? sp :","(MIX == 4 || MIX == 7 ? sp :")
rep("if (F && MIX) { float p0","if (F && MIX && MIX < 5) { float p0")
a=s.index("        al = fmaf(KG_NIB2F(tl, 0), a.x, al); al = fmaf(KG_NIB2F(tl, 1), a.y, al);\n        if (MIX == 2)")
s=s[:a]+'''        if (MIX >= 5) {
            constexpr bool two = MIX == 6; tl |= two ? 0x80800000u : 0x80000000u; th |= two ? 0x80800000u : 0x80000000u;
            al = fmaf(KG_NIB2F(tl, 0), a.x, al); al = fmaf(KG_NIB2F(tl, 1), a.y, al); if (two) il = fmaf(KG_U8F(tl, 2), a.z, il); else al = fmaf(KG_NIB2F(tl, 2), a.z, al); il = fmaf(KG_U8F(tl, 3), a.w, il);
            ah = fmaf(KG_NIB2F(th, 0), c.x, ah); ah = fmaf(KG_NIB2F(th, 1), c.y, ah); if (two) ih = fmaf(KG_U8F(th, 2), c.z, ih); else ah = fmaf(KG_NIB2F(th, 2), c.z, ah); ih = fmaf(KG_U8F(th, 3), c.w, ih);
            continue;
        }
'''+s[a:]
rep("    if (MIX) return fmaf(d, fmaf(scl,","    if (MIX >= 5) { al = fmaf(il, 1.0f/256, al); ah = fmaf(ih, 1.0f/256, ah); }\n    if (MIX && MIX < 5) return fmaf(d, fmaf(scl,")
a=s.index("void kx_iq4nl("); b=s.index("\n}\n",a); f=s[a:b]
for k in "0123": f=f.replace("KG_IQ4NL_B"+k,"(KG_IQ4NL_B%s ^ KX_FLIP)"%k)
s=s[:a]+f+s[b:]; s="#define KX_FLIP (MIX == 7 ? 0x80808080u : 0u)\n"+s
# cubic fit of the codebook in u = 0.5 + n/256
v=[-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]
from fractions import Fraction as Q
X=[Q(1,2)+Q(n,256) for n in range(16)]
M=[[sum(x**(r+c) for x in X) for c in range(4)]+[sum(x**r*y for x,y in zip(X,v))] for r in range(4)]
for c in range(4):
    p=M[c][c]; M[c]=[z/p for z in M[c]]
    for r in range(4):
        if r!=c: f=M[r][c]; M[r]=[z-f*w for z,w in zip(M[r],M[c])]
C=[float(M[r][4]) for r in range(4)]
err=[sum(C[q]*float(x)**q for q in range(4))-y for x,y in zip(X,v)]
print('rmse',(sum(e*e for e in err)/16)**.5,'max',max(map(abs,err)))
s="".join("#define PC%d %.9ef\n"%(q,C[q]) for q in range(4))+s
open('/tmp/lk-work/moe2/kepler-gemv.cu','w').write(s)
open('/tmp/lk-work/moe2/mix.cu','w').write(r'''// Weight decode of the production kernels: PRMT only against a mix with I2F, and a cubic instead of the iq4_xs codebook. -DMIX=n, see mkmix.py
#include "cold.cuh"
static constexpr int NE = 128, NSET = 64;
static char * W; static float * X, * Y; static int * ID; static const size_t GAP = (size_t) 14 << 20;
template <typename F> static void rep(const char * n, int ny, F f) {
    std::vector<float> o(ny), r(ny); double e = 0, m = 0; CK(cudaMemset(Y, 0, ny*4)); f(0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(o.data(), Y, ny*4, cudaMemcpyDeviceToHost));
    char fn[200]; snprintf(fn, sizeof fn, "/tmp/mixref-%s.bin", n); for (char * c = fn + 5; *c; ++c) if (*c == ' ' || *c == '/') *c = '_';
    if (MIX == 0) { FILE * g = fopen(fn, "wb"); fwrite(o.data(), 4, ny, g); fclose(g); }
    { FILE * g = fopen(fn, "rb"); if (fread(r.data(), 4, ny, g)) {} fclose(g); }
    for (int i = 0; i < ny; ++i) { e += (o[i]-r[i])*(double) (o[i]-r[i]); m += r[i]*(double) r[i]; }
    const double w = cold_tm([&](int i) { f(i); }, 96), c = cold_time([&](int i) { f(i); });
    printf("MIX %d %-18s warm %6.2f  cold %6.2f us  rel err %.1e\n", MIX, n, w, c, sqrt(e/m)); fflush(stdout);
}
int main() {
    srand(1); cold_init();
    std::vector<uint16_t> h((12*GAP + (1 << 20))/2); for (auto & v : h) v = (uint16_t) (0x1000 + rand() % 0x2000);
    CK(cudaMalloc(&W, h.size()*2)); CK(cudaMemcpy(W, h.data(), h.size()*2, cudaMemcpyHostToDevice)); CK(cudaMalloc(&X, 1 << 17)); CK(cudaMalloc(&Y, 1 << 20)); CK(cudaMalloc(&ID, NSET*16*4));
    std::vector<float> x(1 << 15); for (auto & v : x) v = rand()/(float) RAND_MAX - 0.5f; CK(cudaMemcpy(X, x.data(), 1 << 17, cudaMemcpyHostToDevice));
    std::vector<int> id(NSET*16); for (auto & v : id) v = rand() % NE; CK(cudaMemcpy(ID, id.data(), id.size()*4, cudaMemcpyHostToDevice));
    auto moe = [&](int i, bool glu, int bb) { kg_args a = {}; a.n_used = 8; a.ne11 = glu ? 1 : 8; a.ids_s0 = 1; a.ids_s1 = 8; a.ids = ID + (i % NSET)*16; a.W = W; a.x = X; a.y = Y;
        a.nb = glu ? 8 : 1; a.nrows = glu ? 256 : 2048; a.row_stride = a.nb*bb; a.s_expert = (int64_t) a.nrows*a.row_stride; a.W2 = W + NE*a.s_expert; if (!glu) a.W2 = nullptr;
        a.s_x_slot = glu ? 0 : 256; a.s_x_tok = 2048; a.s_y_slot = a.nrows; a.s_y_tok = 8*a.nrows; return a; };
    rep("iq4_xs GLU", 16*256, [&](int i) { kx_glu<0, 1, 12><<<dim3(64, 16), 64>>>(moe(i, true, 136)); });
    rep("q4_K GLU", 16*256, [&](int i) { kx_glu<1, 2, 12><<<dim3(64, 16), 64>>>(moe(i, true, 144)); });
    rep("q4_K down", 16*2048, [&](int i) { kx_down<1, 2, 4, 4><<<dim3(16, 16), 128>>>(moe(i, false, 144)); });
    rep("q5_K down", 16*2048, [&](int i) { kx_down<2, 2, 4, 6><<<dim3(16, 16), 128>>>(moe(i, false, 176)); });
    rep("q8r 6144+32", 2*(6144+32), [&](int i) { kg_multi_args a = {}; a.x = X; a.row_stride = 2176; a.s_x_tok = 2048; a.nb = 64; a.n_mats = 2; a.W0 = W + (i % 12)*GAP; a.W1 = a.W0 + (size_t) 6144*2176; a.y0 = Y; a.y1 = Y + 2*6144;
        a.nr0 = 6144; a.nr1 = 32; a.sy0 = 6144; a.sy1 = 32; a.ng0 = 1536; a.ng1 = a.ng2 = 1536 + 8; kepler_gemv_q8r_t2_multi<4, 4, 2, 4, 2, true><<<90, 128>>>(a); });
    rep("q8r 260x8192", 2*260, [&](int i) { kg_args a = {}; a.W = W + (i % 12)*GAP; a.x = X; a.y = Y; a.nb = 256; a.row_stride = 8704; a.nrows = 260; a.s_x_tok = 8192; a.s_y_tok = 260; kepler_gemv_q8r_t2<16, 4, 2, 1, 2, true, false, false><<<15, 512>>>(a); });
}
''')
