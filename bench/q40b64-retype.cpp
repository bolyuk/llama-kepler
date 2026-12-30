// Copy a GGUF; the bytes of its IQ4_XS expert weights (blk.*.ffn_{gate,up}_exps) are replaced by "Q4_0 b64" made from their own IQ4_XS values.
// The type in the file stays IQ4_XS (same size, 1088 bytes per 2048 weights): only a build with KG_Q40B64=1 reads such a file correctly.
// For speed tests: plain rounding, no GPTQ. Row = 32 F16 scales (one per 64 weights), then 1024 bytes: every 32 weights = 4 words, word w holds weights
// 8w..8w+3 in the low and 8w+4..8w+7 in the high nibbles of its bytes; weight = (q - 8)*d.
// build: g++ -O3 -march=native -fopenmp -std=c++17 -I<llama>/ggml/include q40b64-retype.cpp -L<build>/bin -lggml-base -Wl,-rpath,<build>/bin
#include "ggml.h"
#include "gguf.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
static void die(const char * m, const char * a = "") { fprintf(stderr, "error: %s %s\n", m, a); exit(1); }
static double quant(const float * x, uint8_t * q, ggml_fp16_t & dh) { // 64 weights
    float mx = 0; for (int i = 0; i < 64; ++i) if (fabsf(x[i]) > fabsf(mx)) mx = x[i];
    double best = 1e30, xx = 0; float bd = 0; for (int i = 0; i < 64; ++i) xx += (double) x[i]*x[i];
    for (int s = 0; s < 2; ++s) for (float div = 6.6f; div < 9.6f; div += 0.1f) {
        const float d = (s ? 1 : -1)*mx/div; if (d == 0) continue; double xq = 0, qq = 0;
        for (int i = 0; i < 64; ++i) { const int v = std::max(-8, std::min(7, (int) lrintf(x[i]/d))); xq += (double) x[i]*v; qq += v*v; }
        if (qq > 0 && xx - xq*xq/qq < best) { best = xx - xq*xq/qq; bd = xq/qq; }
    }
    dh = ggml_fp32_to_fp16(bd); const float d = ggml_fp16_to_fp32(dh); double e = 0;
    for (int i = 0; i < 64; ++i) { const int v = d == 0 ? 0 : std::max(-8, std::min(7, (int) lrintf(x[i]/d))); q[i] = v + 8; e += (x[i] - v*d)*(double) (x[i] - v*d); }
    return e;
}
int main(int argc, char ** argv) {
    if (argc != 3) die("usage: q40b64-retype in out");
    ggml_context * ctx = nullptr; gguf_init_params ip = { true, &ctx }; gguf_context * g = gguf_init_from_file(argv[1], ip); FILE * fi = fopen(argv[1], "rb");
    if (!g || !fi) die("open", argv[1]);
    const int64_t n = gguf_get_n_tensors(g); FILE * f = fopen(argv[2], "wb"); if (!f) die("write", argv[2]);
    std::vector<char> buf(16 << 20); size_t left = gguf_get_data_offset(g); // header unchanged
    auto copy = [&](size_t l) { while (l) { const size_t k = std::min(l, buf.size()); if (fread(buf.data(), 1, k, fi) != k || fwrite(buf.data(), 1, k, f) != k) die("io"); l -= k; } };
    copy(left); int nr = 0; double se = 0, sx = 0; size_t pos = 0;
    for (int64_t i = 0; i < n; ++i) {
        const ggml_tensor * t = ggml_get_tensor(ctx, gguf_get_tensor_name(g, i)); const size_t off = gguf_get_tensor_offset(g, i), sz = gguf_get_tensor_size(g, i);
        copy(off - pos); pos = off + sz;
        if (t->type != GGML_TYPE_IQ4_XS || !strstr(t->name, "_exps.")) { copy(sz); continue; }
        const int64_t K = t->ne[0], R = t->ne[1]*t->ne[2]; const size_t rs = K/256*136; if (K != 2048 || rs*R != sz) die("shape", t->name);
        std::vector<uint8_t> in(sz), out(sz); if (fread(in.data(), 1, sz, fi) != sz) die("read");
#pragma omp parallel for schedule(static) reduction(+:se,sx)
        for (int64_t r = 0; r < R; ++r) {
            float x[2048]; uint8_t q[2048]; ggml_get_type_traits(GGML_TYPE_IQ4_XS)->to_float(in.data() + r*rs, x, K); uint8_t * o = out.data() + r*rs;
            for (int b = 0; b < 32; ++b) { ggml_fp16_t h; se += quant(x + 64*b, q + 64*b, h); memcpy(o + 2*b, &h, 2); }
            for (int k = 0; k < 2048; ++k) sx += (double) x[k]*x[k];
            for (int w = 0; w < 256; ++w) for (int k = 0; k < 4; ++k) o[64 + 4*w + k] = q[8*w + k] | (q[8*w + 4 + k] << 4);
        }
        if (fwrite(out.data(), 1, sz, f) != sz) die("io"); printf("%d %s rel. error so far %.5f\n", ++nr, t->name, se/sx); fflush(stdout);
    }
    int c; while ((c = fgetc(fi)) != EOF) fputc(c, f);
    if (fclose(f)) die("close"); printf("wrote %s, %d weights\n", argv[2], nr);
}
