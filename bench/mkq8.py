# bench: old kernels (git HEAD) next to the patched file
import subprocess,re
new=open('/tmp/lk-src/ggml/src/ggml-cuda/kepler-gemv.cu').read(); old=subprocess.check_output(['git','-C','/tmp/lk-src','show','HEAD:ggml/src/ggml-cuda/kepler-gemv.cu'],text=True)
def cut(name,sig,end):
    i=old.index(sig); i=old.rindex('template <',0,i); j=old.index(end,i); return old[i:j].replace(name+'(','old_'+name[len('kepler_gemv_'):]+'(')
o=cut('kepler_gemv_q8r_t2','kepler_gemv_q8r_t2(const kg_args a)','// The persistent kernels launch MINB blocks per SMX')
o+=cut('kepler_gemv_q8r_t2_multi','kepler_gemv_q8r_t2_multi(const','bool ggml_cuda_kepler_gemv_q8r_multi(')
open('/tmp/lk-work/moe2/kepler-gemv.cu','w').write(new)
open('/tmp/lk-work/moe2/q8adr.cu','w').write(r'''// Persistent q8r kernels: shorter address arithmetic against the kernels before it. 2 tokens, warm and cold (bench/cold.cuh)
#include "cold.cuh"
'''+o+r'''
static char * W; static float * X, * Y; static std::vector<float> REF; static const size_t GAP = (size_t) 14 << 20;
template <typename A, typename F> static void rep(const char * n, int ny, bool ref, A mk, F f) {
    std::vector<float> o(ny); double e = 0, m = 0; CK(cudaMemset(Y, 0, ny*4)); f(mk(0)); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(o.data(), Y, ny*4, cudaMemcpyDeviceToHost)); if (ref) REF = o;
    for (int i = 0; i < ny; ++i) { e = fmax(e, fabs(o[i] - REF[i])); m = fmax(m, fabs(REF[i])); if (o[i] != o[i]) e = INFINITY; }
    const double w = cold_tm([&](int i) { f(mk(i)); }, 96), c = cold_time([&](int i) { f(mk(i)); });
    printf("  %-58s warm %6.2f  cold %6.2f us  err %.1e of %.1e\n", n, w, c, e, m); fflush(stdout);
}
#define BOTH(ny, mk, OLD, NEW, GRID, BLK) rep("old " #OLD " grid " #GRID, ny, true, mk, [&](decltype(mk(0)) a) { OLD<<<GRID, BLK>>>(a); }); rep("new " #NEW " grid " #GRID, ny, false, mk, [&](decltype(mk(0)) a) { NEW<<<GRID, BLK>>>(a); });
#define ONLY(ny, mk, NEW, GRID, BLK) rep("new " #NEW " grid " #GRID, ny, false, mk, [&](decltype(mk(0)) a) { NEW<<<GRID, BLK>>>(a); });
#define COMMA ,
int main() {
    srand(1); cold_init(); cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("== %s\n", p.name);
    std::vector<uint16_t> h((12*GAP + (1 << 20))/2); for (auto & v : h) v = (uint16_t) (0x1000 + rand() % 0x2000);
    CK(cudaMalloc(&W, h.size()*2)); CK(cudaMemcpy(W, h.data(), h.size()*2, cudaMemcpyHostToDevice)); CK(cudaMalloc(&X, 1 << 17)); CK(cudaMalloc(&Y, 1 << 20));
    std::vector<float> x(1 << 15); for (auto & v : x) v = rand()/(float) RAND_MAX - 0.5f; CK(cudaMemcpy(X, x.data(), 1 << 17, cudaMemcpyHostToDevice));
    auto multi = [&](int i) { kg_multi_args a = {}; a.x = X; a.row_stride = 2176; a.s_x_tok = 2048; a.nb = 64; a.n_mats = 2; a.W0 = W + (i % 12)*GAP; a.W1 = a.W0 + (size_t) 6144*2176; a.y0 = Y; a.y1 = Y + 2*6144; a.nr0 = 6144; a.nr1 = 46; a.sy0 = 6144; a.sy1 = 46; a.ng0 = 1536; a.ng1 = a.ng2 = 1536 + 12; return a; };
    for (int S = 0; S < 2; ++S) for (int nt = 2; nt <= 4; ++nt) {
        const int R0 = S ? 4096 : 6144, R1 = S ? 256 : 32, R2 = S ? 256 : 0, ny = nt*(R0 + R1 + R2);
        auto mk = [=](int i) { kg_multi_args a = {}; a.x = X; a.row_stride = 2176; a.s_x_tok = 2048; a.nb = 64; a.n_mats = S ? 3 : 2; a.W0 = W + (i % 12)*GAP; a.W1 = a.W0 + (size_t) R0*2176; a.W2 = a.W1 + (size_t) R1*2176; a.y0 = Y; a.y1 = Y + nt*R0; a.y2 = a.y1 + nt*R1;
            a.nr0 = R0; a.nr1 = R1; a.nr2 = R2; a.sy0 = R0; a.sy1 = R1; a.sy2 = R2; const int r = nt == 4 ? 8 : 4; a.ng0 = R0/r; a.ng1 = a.ng0 + R1/r; a.ng2 = a.ng1 + R2/r; return a; };
        printf(" %d + %d + %d rows, %d tokens\n", R0, R1, R2, nt);
        if (nt == 2) { BOTH(ny, mk, (old_q8r_t2_multi<4, 4, 2, 4, 2, true>), (kepler_gemv_q8r_t2_multi<4, 4, 2, 4, 2, true>), 90, 128) BOTH(ny, mk, (old_q8r_t2_multi<4, 4, 2, 4, 2, true>), (kepler_gemv_q8r_t2_multi<4, 4, 2, 4, 2, true>), 150, 128)
            ONLY(ny, mk, (kepler_gemv_q8r_t2_multi<4, 4, 2, 6, 2, true>), 90, 128) }
        if (nt == 3) { BOTH(ny, mk, (old_q8r_t2_multi<4, 4, 2, 4, 3, true>), (kepler_gemv_q8r_t2_multi<4, 4, 2, 4, 3, true>), 120, 128) ONLY(ny, mk, (kepler_gemv_q8r_t2_multi<4, 4, 2, 4, 3, true>), 60, 128) ONLY(ny, mk, (kepler_gemv_q8r_t2_multi<4, 4, 2, 6, 3, true>), 90, 128) }
        if (nt == 4) { BOTH(ny, mk, (old_q8r_t2_multi<4, 8, 2, 4, 4, false>), (kepler_gemv_q8r_t2_multi<4, 8, 2, 4, 4, false>), 60, 128) BOTH(ny, mk, (old_q8r_t2_multi<4, 8, 2, 4, 4, false>), (kepler_gemv_q8r_t2_multi<4, 8, 2, 4, 4, false>), 120, 128) }
    }
}
''')
