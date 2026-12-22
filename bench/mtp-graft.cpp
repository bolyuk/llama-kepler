// Write a copy of a GGUF model with its MTP block (blk.40.*) taken from an MTP sidecar GGUF of the same layout.
// Tensors keep the sidecar's type (e.g. q8_0 instead of q5_K); the MTP experts stay from the base unless --experts.
// usage: mtp-graft <base.gguf> <sidecar.gguf> <out.gguf> [--experts]
// build: g++ -O2 -std=c++17 -I<llama>/ggml/include mtp-graft.cpp -L<build>/bin -lggml-base -Wl,-rpath,<build>/bin
#include "ggml.h"
#include "gguf.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct model { ggml_context * ctx = nullptr; gguf_context * g = nullptr; FILE * f = nullptr; };
static void die(const char * m, const char * a = "") { fprintf(stderr, "error: %s %s\n", m, a); exit(1); }
static model load(const char * p) {
    model m; gguf_init_params ip = { /*no_alloc =*/ true, &m.ctx };
    m.g = gguf_init_from_file(p, ip); m.f = fopen(p, "rb");
    if (!m.g || !m.f) die("cannot open", p);
    return m;
}
int main(int argc, char ** argv) {
    if (argc < 4) die("usage: mtp-graft base sidecar out [--experts]");
    const bool experts = argc > 4 && !strcmp(argv[4], "--experts");
    model a = load(argv[1]), b = load(argv[2]);
    gguf_context * o = gguf_init_empty();
    gguf_set_kv(o, a.g);
    const int64_t n = gguf_get_n_tensors(a.g);
    std::vector<std::pair<model *, int64_t>> src; int swapped = 0;
    for (int64_t i = 0; i < n; ++i) {
        const std::string name = gguf_get_tensor_name(a.g, i);
        ggml_tensor * ta = ggml_get_tensor(a.ctx, name.c_str()); model * m = &a; int64_t id = i; ggml_tensor * t = ta;
        const bool exps = name.find("_exps.") != std::string::npos;
        if (name.rfind("blk.40.", 0) == 0 && (!exps || experts)) {
            t = ggml_get_tensor(b.ctx, name.c_str());
            if (!t || !ggml_are_same_shape(ta, t)) die("missing or different shape:", name.c_str());
            m = &b; id = gguf_find_tensor(b.g, name.c_str()); ++swapped;
        }
        gguf_add_tensor(o, t); src.push_back({ m, id });
    }
    FILE * f = fopen(argv[3], "wb"); if (!f) die("cannot write", argv[3]);
    std::vector<char> meta(gguf_get_meta_size(o)); gguf_get_meta_data(o, meta.data());
    if (fwrite(meta.data(), 1, meta.size(), f) != meta.size()) die("write");
    std::vector<char> buf(16 << 20); size_t pos = 0;
    const size_t al = gguf_get_alignment(o);
    for (int64_t i = 0; i < n; ++i) {
        model * m = src[i].first; const int64_t id = src[i].second; size_t left = gguf_get_tensor_size(m->g, id);
        if (left != gguf_get_tensor_size(o, i) || pos != gguf_get_tensor_offset(o, i)) die("layout", gguf_get_tensor_name(o, i));
        fseeko(m->f, gguf_get_data_offset(m->g) + gguf_get_tensor_offset(m->g, id), SEEK_SET);
        pos += left;
        while (left) {
            const size_t k = left < buf.size() ? left : buf.size();
            if (fread(buf.data(), 1, k, m->f) != k || fwrite(buf.data(), 1, k, f) != k) die("io");
            left -= k;
        }
        for (; pos % al; ++pos) fputc(0, f);
    }
    if (fclose(f)) die("close");
    printf("wrote %s: %d of %lld tensors from the sidecar\n", argv[3], swapped, (long long) n);
}
