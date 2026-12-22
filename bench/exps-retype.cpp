// Copy a GGUF with its IQ4_XS expert weights (blk.*.ffn_{gate,up}_exps) requantized to Q4_K from their own IQ4_XS values.
// For speed tests only: the quality is that of IQ4_XS at best. usage: exps-retype <in.gguf> <out.gguf>
// build: g++ -O3 -march=native -fopenmp -std=c++17 -I<llama>/ggml/include exps-retype.cpp -L<build>/bin -lggml-base -Wl,-rpath,<build>/bin
#include "ggml.h"
#include "gguf.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
static void die(const char * m, const char * a = "") { fprintf(stderr, "error: %s %s\n", m, a); exit(1); }
int main(int argc, char ** argv) {
    if (argc != 3) die("usage: exps-retype in out");
    ggml_context * ctx = nullptr; gguf_init_params ip = { true, &ctx }; gguf_context * g = gguf_init_from_file(argv[1], ip); FILE * fi = fopen(argv[1], "rb");
    if (!g || !fi) die("open", argv[1]);
    gguf_context * o = gguf_init_empty(); gguf_set_kv(o, g); const int64_t n = gguf_get_n_tensors(g); std::vector<char> re(n);
    for (int64_t i = 0; i < n; ++i) {
        ggml_tensor * t = ggml_get_tensor(ctx, gguf_get_tensor_name(g, i)); gguf_add_tensor(o, t);
        if (t->type == GGML_TYPE_IQ4_XS && strstr(t->name, "_exps.")) { re[i] = 1; gguf_set_tensor_type(o, t->name, GGML_TYPE_Q4_K); }
    }
    FILE * f = fopen(argv[2], "wb"); if (!f) die("write", argv[2]);
    std::vector<char> meta(gguf_get_meta_size(o)), buf(16 << 20); gguf_get_meta_data(o, meta.data()); fwrite(meta.data(), 1, meta.size(), f);
    ggml_quantize_init(GGML_TYPE_Q4_K); size_t pos = 0; int nr = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (pos != gguf_get_tensor_offset(o, i)) die("layout");
        fseeko(fi, gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i), SEEK_SET); size_t left = gguf_get_tensor_size(g, i);
        if (re[i]) {
            const ggml_tensor * t = ggml_get_tensor(ctx, gguf_get_tensor_name(g, i)); const int64_t K = t->ne[0], R = t->ne[1], E = t->ne[2];
            std::vector<char> in(left), out(gguf_get_tensor_size(o, i)); if (fread(in.data(), 1, left, fi) != left) die("read");
            const size_t rs = left/(R*E), ro = out.size()/(R*E);
#pragma omp parallel for schedule(dynamic)
            for (int64_t e = 0; e < E; ++e) {
                std::vector<float> x(K*R); ggml_get_type_traits(GGML_TYPE_IQ4_XS)->to_float(in.data() + e*R*rs, x.data(), K*R);
                ggml_quantize_chunk(GGML_TYPE_Q4_K, x.data(), out.data() + e*R*ro, 0, R, K, nullptr);
            }
            if (fwrite(out.data(), 1, out.size(), f) != out.size()) die("io"); pos += out.size(); printf("%d\r", ++nr); fflush(stdout);
        } else for (pos += left; left; ) { const size_t k = std::min(left, buf.size()); if (fread(buf.data(), 1, k, fi) != k || fwrite(buf.data(), 1, k, f) != k) die("io"); left -= k; }
        for (; pos % gguf_get_alignment(o); ++pos) fputc(0, f);
    }
    if (fclose(f)) die("close"); printf("wrote %s, %d weights IQ4_XS -> Q4_K\n", argv[2], nr);
}
