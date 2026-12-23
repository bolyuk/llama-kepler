// Copy a GGUF with the gate/up experts (or the down experts) of some layers requantized from their BF16 originals (file from st_exps.py).
// Prints the relative squared error against BF16 of the old and the new weights per layer (mean over all experts).
// Same type as before: also the share of blocks that come out identical (is this the source and the importance matrix of the file?).
// usage: exps-graft <in.gguf> <exps.bin> <type: q4_K | q8_0 | iq4_xs ...> <out.gguf | -> [imatrix.gguf]   ("-": errors only)
// build: g++ -O3 -march=native -fopenmp -std=c++17 -I<llama>/ggml/include exps-graft.cpp -L<build>/bin -lggml-base -Wl,-rpath,<build>/bin
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
static void die(const char * m, const char * a = "") { fprintf(stderr, "error: %s %s\n", m, a); exit(1); }
static void rd(FILE * f, off_t at, void * p, size_t n) { if (fseeko(f, at, SEEK_SET) || fread(p, 1, n, f) != n) die("read"); }
int main(int argc, char ** argv) {
    if (argc != 5 && argc != 6) die("usage: exps-graft in exps.bin type out|- [imatrix]");
    ggml_type ty = GGML_TYPE_COUNT;
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) if (ggml_type_name((ggml_type) i) && !strcmp(ggml_type_name((ggml_type) i), argv[3])) ty = (ggml_type) i;
    if (ty == GGML_TYPE_COUNT) die("type", argv[3]);
    FILE * fb = fopen(argv[2], "rb"); if (!fb) die("open", argv[2]);
    std::map<int, std::pair<off_t, size_t>> src; int l; size_t nb = 0;
    while (fscanf(fb, "%d %zu", &l, &nb) == 2) { if (fgetc(fb) != '\n') die("format"); src[l] = { ftello(fb), nb }; fseeko(fb, nb, SEEK_CUR); }
    const bool down = nb == (size_t) 512*2048*256*2; // else gate + up in one tensor, twice the size
    ggml_context * ctx = nullptr; gguf_init_params ip = { true, &ctx }; gguf_context * g = gguf_init_from_file(argv[1], ip); FILE * fi = fopen(argv[1], "rb");
    if (!g || !fi) die("open", argv[1]);
    ggml_context * ictx = nullptr; if (argc == 6) { gguf_init_params jp = { false, &ictx }; if (!gguf_init_from_file(argv[5], jp)) die("open", argv[5]); }
    gguf_context * o = gguf_init_empty(); gguf_set_kv(o, g); const int64_t n = gguf_get_n_tensors(g); std::vector<int> lay(n, -1);
    for (int64_t i = 0; i < n; ++i) {
        ggml_tensor * t = ggml_get_tensor(ctx, gguf_get_tensor_name(g, i)); gguf_add_tensor(o, t); int b = -1;
        if (sscanf(t->name, "blk.%d.", &b) == 1 && src.count(b) && (down ? strstr(t->name, "ffn_down_exps.") != nullptr : strstr(t->name, "ffn_gate_exps.") || strstr(t->name, "ffn_up_exps."))) { lay[i] = b; gguf_set_tensor_type(o, t->name, ty); }
    }
    FILE * f = strcmp(argv[4], "-") ? fopen(argv[4], "wb") : nullptr; if (!f && strcmp(argv[4], "-")) die("write", argv[4]);
    std::vector<char> meta(gguf_get_meta_size(o)), buf(16 << 20); gguf_get_meta_data(o, meta.data()); if (f) fwrite(meta.data(), 1, meta.size(), f);
    ggml_quantize_init(ty); size_t pos = 0; int nr = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (pos != gguf_get_tensor_offset(o, i)) die("layout");
        const off_t at = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i); size_t left = gguf_get_tensor_size(g, i);
        if (lay[i] >= 0) {
            const ggml_tensor * t = ggml_get_tensor(ctx, gguf_get_tensor_name(g, i)); const int64_t K = t->ne[0], R = t->ne[1], E = t->ne[2]; const bool up = strstr(t->name, "ffn_up_exps.");
            const auto s = src[lay[i]]; const int two = down ? 1 : 2; if (s.second != (size_t) (two*K*R*E*2)) die("shape", t->name);
            std::vector<char> in(left), out(gguf_get_tensor_size(o, i)); rd(fi, at, in.data(), left); std::vector<ggml_bf16_t> w(two*K*R*E); rd(fb, s.first, w.data(), s.second);
            const float * im = nullptr; int64_t ime = 0;
            if (ictx) { ggml_tensor * m = ggml_get_tensor(ictx, (std::string(t->name) + ".in_sum2").c_str()); if (!m || m->ne[0] != K) die("imatrix", t->name); im = (const float *) m->data; ime = m->ne[1]; }
            const size_t ri = left/(R*E), ro = out.size()/(R*E); double e0 = 0, e1 = 0, ss = 0; int64_t same = 0; const size_t bs = ggml_type_size(ty); const auto from0 = ggml_get_type_traits(t->type)->to_float, from1 = ggml_get_type_traits(ty)->to_float;
#pragma omp parallel for schedule(dynamic) reduction(+:e0,e1,ss,same)
            for (int64_t e = 0; e < E; ++e) {
                std::vector<float> x(K*R), y(K*R); ggml_bf16_to_fp32_row(w.data() + (two*e + up)*K*R, x.data(), K*R);
                std::vector<float> q; if (im) { q.assign(im + (ime == E ? e : 0)*K, im + (ime == E ? e : 0)*K + K); if (*std::max_element(q.begin(), q.end()) <= 0) q.clear(); }
                ggml_quantize_chunk(ty, x.data(), out.data() + e*R*ro, 0, R, K, q.empty() ? nullptr : q.data());
                double a = 0, b = 0, c = 0; from0(in.data() + e*R*ri, y.data(), K*R); for (int64_t j = 0; j < K*R; ++j) { const double d = y[j] - x[j]; a += d*d; c += (double) x[j]*x[j]; }
                from1(out.data() + e*R*ro, y.data(), K*R); for (int64_t j = 0; j < K*R; ++j) { const double d = y[j] - x[j]; b += d*d; }
                e0 += a/c; e1 += b/c; ss += 1;
                if (t->type == ty) for (size_t j = 0; j < R*ro; j += bs) same += !memcmp(in.data() + e*R*ri + j, out.data() + e*R*ro + j, bs);
            }
            printf("%-28s %s %.5f  ->  %s %.5f", t->name, ggml_type_name(t->type), e0/ss, argv[3], e1/ss); if (t->type == ty) printf("  identical blocks %.2f %%", 100.0*same*bs/out.size()); puts(""); fflush(stdout); ++nr;
            if (f && fwrite(out.data(), 1, out.size(), f) != out.size()) die("io"); pos += out.size();
        } else if (f) { fseeko(fi, at, SEEK_SET); for (pos += left; left; ) { const size_t k = std::min(left, buf.size()); if (fread(buf.data(), 1, k, fi) != k || fwrite(buf.data(), 1, k, f) != k) die("io"); left -= k; } }
        else pos += left;
        for (; pos % gguf_get_alignment(o); ++pos) if (f) fputc(0, f);
    }
    if (f && fclose(f)) die("close"); printf("%d weights from BF16\n", nr);
}
