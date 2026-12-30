// Copy a GGUF; the bytes of its IQ4_XS expert weights (blk.L.ffn_{gate,up}_exps) are replaced by the GPTQ "Q4_0 b64" tensors
// DIR/blk.L.ffn_{gate,up}_exps.q40b64 (raw rows of 1088 bytes, layout in q40b64-retype.cpp). They get the type
// Q4_0_B64 (142, patch 0160), which has the same size: only the 48 type numbers in the header change. Other builds refuse the file.
// --tag FILE: change these numbers in a file that already holds the new weights under the type IQ4_XS.
// Every new tensor is compared with the IQ4_XS values it replaces: |new - old|^2 / |old|^2. Both approximate the same weights, so a
// large value (wrong expert, row or nibble order gives about 2) stops the program before the file is finished.
// build: g++ -O3 -march=native -fopenmp -std=c++17 -I<llama>/ggml/include q40b64-inject.cpp -L<build>/bin -lggml-base -Wl,-rpath,<build>/bin
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static void die(const char * m, const char * a = "") { fprintf(stderr, "error: %s %s\n", m, a); exit(1); }
static bool expert(const ggml_tensor * t) { return t->type == GGML_TYPE_IQ4_XS && strstr(t->name, "_exps."); }
// the header with the new types; it has to be as long as the old one
static std::vector<char> header(gguf_context * g, const ggml_context * ctx) {
    int n = 0; const size_t data = gguf_get_data_offset(g);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const char * name = gguf_get_tensor_name(g, i); const size_t off = gguf_get_tensor_offset(g, i), sz = gguf_get_tensor_size(g, i);
        if (expert(ggml_get_tensor(const_cast<ggml_context *>(ctx), name))) { gguf_set_tensor_type(g, name, GGML_TYPE_Q4_0_B64); ++n; }
        if (gguf_get_tensor_offset(g, i) != off || gguf_get_tensor_size(g, i) != sz) die("layout changed", name);
    }
    if (gguf_get_meta_size(g) != data || n == 0) die("header");
    std::vector<char> h(data); gguf_get_meta_data(g, h.data()); printf("%d tensors get the type %s\n", n, ggml_type_name(GGML_TYPE_Q4_0_B64)); return h;
}
int main(int argc, char ** argv) {
    if (argc == 3 && !strcmp(argv[1], "--tag")) {
        ggml_context * ctx = nullptr; gguf_init_params ip = { true, &ctx }; gguf_context * g = gguf_init_from_file(argv[2], ip); FILE * f = fopen(argv[2], "r+b"); if (!g || !f) die("open", argv[2]);
        const std::vector<char> h = header(g, ctx); std::vector<char> old(h.size()); if (fread(old.data(), 1, old.size(), f) != old.size()) die("read"); size_t d = 0; for (size_t i = 0; i < h.size(); ++i) d += h[i] != old[i];
        printf("%zu bytes of %zu change\n", d, h.size()); if (d > 48) die("more than the types would change"); // one byte per type
        if (fseeko(f, 0, SEEK_SET) || fwrite(h.data(), 1, h.size(), f) != h.size() || fclose(f)) die("write"); return 0;
    }
    if (argc != 4) die("usage: q40b64-inject in.gguf DIR out.gguf   (out = - : only compare)   or   --tag FILE");
    const bool write = strcmp(argv[3], "-") != 0;
    ggml_context * ctx = nullptr; gguf_init_params ip = { true, &ctx }; gguf_context * g = gguf_init_from_file(argv[1], ip); FILE * fi = fopen(argv[1], "rb");
    if (!g || !fi) die("open", argv[1]);
    FILE * fo = write ? fopen(argv[3], "wb") : nullptr; if (write && !fo) die("write", argv[3]);
    std::vector<char> buf(16 << 20);
    auto copy = [&](size_t l) {
        if (!write) { if (fseeko(fi, l, SEEK_CUR)) die("seek"); return; }
        while (l) { const size_t k = std::min(l, buf.size()); if (fread(buf.data(), 1, k, fi) != k || fwrite(buf.data(), 1, k, fo) != k) die("io"); l -= k; }
    };
    if (write) { const std::vector<char> h = header(g, ctx); if (fwrite(h.data(), 1, h.size(), fo) != h.size() || fseeko(fi, h.size(), SEEK_SET)) die("io"); }
    else copy(gguf_get_data_offset(g));
    size_t pos = 0; int nr = 0, iq = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const ggml_tensor * t = ggml_get_tensor(ctx, gguf_get_tensor_name(g, i)); const size_t off = gguf_get_tensor_offset(g, i), sz = gguf_get_tensor_size(g, i);
        copy(off - pos); pos = off + sz;
        if (!expert(t)) { copy(sz); continue; }
        ++iq;
        std::string p = std::string(argv[2]) + "/" + t->name; const size_t w = p.rfind(".weight"); if (w == std::string::npos) die("name", t->name); p = p.substr(0, w) + ".q40b64";
        FILE * f = fopen(p.c_str(), "rb"); if (!f) die("missing", p.c_str());
        const int64_t K = t->ne[0], R = t->ne[1]*t->ne[2]; const size_t rs = 1088; if (K != 2048 || rs*R != sz) die("shape", t->name);
        std::vector<uint8_t> old(sz), nw(sz); if (fread(old.data(), 1, sz, fi) != sz) die("read", argv[1]);
        if (fread(nw.data(), 1, sz, f) != sz || fgetc(f) != EOF) die("size", p.c_str()); fclose(f);
        double se = 0, sx = 0, worst = 0; int diff = 0;
#pragma omp parallel for schedule(static) reduction(+:se,sx,diff) reduction(max:worst)
        for (int64_t r = 0; r < R; ++r) {
            float x[2048], z[2048]; ggml_get_type_traits(GGML_TYPE_IQ4_XS)->to_float(old.data() + r*rs, x, K); const uint8_t * o = nw.data() + r*rs; ggml_get_type_traits(GGML_TYPE_Q4_0_B64)->to_float(o, z, K); double e = 0, s = 0;
            for (int k = 0; k < 2048; ++k) {
                ggml_fp16_t h; memcpy(&h, o + 2*(k/64), 2); const uint8_t b = o[64 + 4*(k/8) + k % 4]; const int q = k % 8 < 4 ? b & 15 : b >> 4;
                const double y = (q - 8)*(double) ggml_fp16_to_fp32(h); diff += y != (double) z[k]; e += (y - x[k])*(y - x[k]); s += (double) x[k]*x[k];
            }
            se += e; sx += s; worst = std::max(worst, s > 0 ? e/s : 0);
        }
        printf("%2d %s difference %.4f, worst row %.3f\n", ++nr, t->name, se/sx, worst); fflush(stdout);
        if (diff) die("ggml reads the row differently:", t->name);
        if (!(se/sx < 0.2)) die("does not match the weights it replaces:", t->name);
        if (write && fwrite(nw.data(), 1, sz, fo) != sz) die("io");
    }
    if (nr != iq || nr == 0) die("count");
    if (write) { int c; while ((c = fgetc(fi)) != EOF) fputc(c, fo); if (fclose(fo)) die("close"); }
    printf("%d tensors replaced%s\n", nr, write ? "" : " (compare only)");
}
