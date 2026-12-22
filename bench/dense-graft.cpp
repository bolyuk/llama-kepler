// Replace the Q8_0 dense weights of blk.0-39 / output_hc of a Qwen4 GGUF by versions made from the BF16 checkpoint.
// usage: dense-graft <base.gguf> <dense-bf16.safetensors> <index.txt> check            compare base Q8_0 with BF16
//                                                                   bf16 <out.gguf>    new file, these weights as BF16
//                                                                   <G> <patch.gguf> [name,..]  in place: Q8_0 with one scale per G blocks
//        of 32 weights (0 = whole row, 1 = plain Q8_0); weights whose name has none of the substrings become plain Q8_0
// index.txt: "name offset bytes rows cols" per line (absolute offsets), from bench/st_index.py.
// build: g++ -O3 -march=native -fopenmp -std=c++17 -I<llama>/ggml/include dense-graft.cpp -L<build>/bin -lggml-base -Wl,-rpath,<build>/bin
#include "ggml.h"
#include "gguf.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
static void die(const std::string & m) { fprintf(stderr, "error: %s\n", m.c_str()); exit(1); }
struct ent { long long off, bytes, rows, cols; };
static std::map<std::string, ent> idx; static FILE * fs;
struct mat { int64_t r = 0, c = 0; std::vector<ggml_bf16_t> v; };
static mat rd(const std::string & n) {
    auto it = idx.find(n); if (it == idx.end()) die("no tensor " + n);
    mat m; m.r = it->second.rows; m.c = it->second.cols; m.v.resize(m.r*m.c);
    if ((long long) m.v.size()*2 != it->second.bytes) die("size " + n);
    fseeko(fs, it->second.off, SEEK_SET); if (fread(m.v.data(), 2, m.v.size(), fs) != m.v.size()) die("read " + n);
    return m;
}
static mat vcat(mat a, const mat & b) { if (a.c != b.c) die("vcat"); a.v.insert(a.v.end(), b.v.begin(), b.v.end()); a.r += b.r; return a; }
// HF order [k head][v per k = 2][dim] -> ggml order [v per k][k head][dim], rows r0..
static void reorder_rows(mat & m, const int64_t r0, const int64_t dim) {
    const int64_t kh = (m.r - r0)/dim/2; const std::vector<ggml_bf16_t> s(m.v.begin() + r0*m.c, m.v.end());
    for (int64_t k = 0; k < kh; ++k) for (int64_t j = 0; j < 2; ++j)
        memcpy(&m.v[(r0 + (j*kh + k)*dim)*m.c], &s[(k*2 + j)*dim*m.c], dim*m.c*2);
}
static void reorder_cols(mat & m, const int64_t dim) {
    const int64_t kh = m.c/dim/2; const std::vector<ggml_bf16_t> s = m.v;
    for (int64_t r = 0; r < m.r; ++r) for (int64_t k = 0; k < kh; ++k) for (int64_t j = 0; j < 2; ++j)
        memcpy(&m.v[r*m.c + (j*kh + k)*dim], &s[r*m.c + (k*2 + j)*dim], dim*2);
}
static bool make(const std::string & n, mat & m) {
    const std::string M = "model.language_model.";
    if (n == "output_hc_down.weight") { m = rd(M + "hyper_connection_mixer.input_mix_weight_down.weight"); return true; }
    if (n == "output_hc_up.weight")   { m = rd(M + "hyper_connection_mixer.input_mix_weight_up.weight"); return true; }
    int l; char k[64]; if (sscanf(n.c_str(), "blk.%d.%63s", &l, k) != 2 || l >= 40) return false;
    const std::string L = M + "layers." + std::to_string(l) + ".", s = k;
    const std::string A = L + "attn_hyper_connection.", F = L + "mlp_hyper_connection.", G = L + "linear_attn.", S = L + "self_attn.", E = L + "mlp.shared_expert.";
    if      (s == "hc_attn_down_inject.weight") m = vcat(rd(A + "input_mix_weight_down.weight"), rd(A + "block_inject_weight.weight"));
    else if (s == "hc_ffn_down_inject.weight")  m = vcat(rd(F + "input_mix_weight_down.weight"), rd(F + "block_inject_weight.weight"));
    else if (s == "hc_attn_up.weight")   m = rd(A + "input_mix_weight_up.weight");
    else if (s == "hc_ffn_up.weight")    m = rd(F + "input_mix_weight_up.weight");
    else if (s == "attn_qkv_gate.weight") { m = rd(G + "in_proj_qkv.weight"); reorder_rows(m, 4096, 128); mat z = rd(G + "in_proj_z.weight"); reorder_rows(z, 0, 128); m = vcat(m, z); }
    else if (s == "ssm_beta_alpha.weight") { m = rd(G + "in_proj_b.weight"); reorder_rows(m, 0, 1); mat a = rd(G + "in_proj_a.weight"); reorder_rows(a, 0, 1); m = vcat(m, a); }
    else if (s == "ssm_out.weight")      { m = rd(G + "out_proj.weight"); reorder_cols(m, 128); }
    else if (s == "attn_q.weight")       m = rd(S + "q_proj.weight");
    else if (s == "attn_k.weight")       m = rd(S + "k_proj.weight");
    else if (s == "attn_v.weight")       m = rd(S + "v_proj.weight");
    else if (s == "attn_output.weight")  m = rd(S + "o_proj.weight");
    else if (s == "ffn_up_shexp.weight")   m = rd(E + "up_proj.weight");
    else if (s == "ffn_gate_shexp.weight") m = rd(E + "gate_proj.weight");
    else if (s == "ffn_down_shexp.weight") m = rd(E + "down_proj.weight");
    else return false;
    return true;
}
struct blk { ggml_fp16_t d; int8_t q[32]; };
static_assert(sizeof(blk) == 34, "");
static void quant(const float * x, blk * b, const int64_t nb, const int64_t G) {
    for (int64_t g = 0; g < nb; g += G) {
        const int64_t e = std::min(nb, g + G); float m = 0; for (int64_t i = 32*g; i < 32*e; ++i) m = fmaxf(m, fabsf(x[i]));
        const float d = m/127.0f, inv = d > 0 ? 1.0f/d : 0.0f; const ggml_fp16_t h = ggml_fp32_to_fp16(d);
        for (int64_t j = g; j < e; ++j) { b[j].d = h; for (int i = 0; i < 32; ++i) b[j].q[i] = (int8_t) roundf(x[32*j + i]*inv); }
    }
}
struct model { ggml_context * ctx = nullptr; gguf_context * g = nullptr; };
static model load(const char * p) { model m; gguf_init_params ip = { true, &m.ctx }; m.g = gguf_init_from_file(p, ip); if (!m.g) die(p); return m; }
int main(int argc, char ** argv) {
    if (argc < 5) die("usage, see the head of the source");
    const std::string mode = argv[4]; const bool check = mode == "check", bf = mode == "bf16";
    fs = fopen(argv[2], "rb"); FILE * fi = fopen(argv[3], "r"); if (!fs || !fi) die("open");
    { char n[256]; ent e; while (fscanf(fi, "%255s %lld %lld %lld %lld", n, &e.off, &e.bytes, &e.rows, &e.cols) == 5) idx[n] = e; }
    model a = load(argv[1]); FILE * fa = fopen(argv[1], "rb");
    const int64_t n = gguf_get_n_tensors(a.g); const size_t da = gguf_get_data_offset(a.g);
    if (bf) {
        gguf_context * o = gguf_init_empty(); gguf_set_kv(o, a.g); std::vector<char> isd(n);
        for (int64_t i = 0; i < n; ++i) { // same set as make()
            ggml_tensor * t = ggml_get_tensor(a.ctx, gguf_get_tensor_name(a.g, i)); gguf_add_tensor(o, t);
            mat m; if (t->type == GGML_TYPE_Q8_0 && make(t->name, m)) { isd[i] = 1; gguf_set_tensor_type(o, t->name, GGML_TYPE_BF16); }
        }
        FILE * f = fopen(argv[5], "wb"); if (!f) die("write"); std::vector<char> meta(gguf_get_meta_size(o)), buf(16 << 20); gguf_get_meta_data(o, meta.data()); fwrite(meta.data(), 1, meta.size(), f);
        size_t pos = 0; int64_t nd = 0;
        for (int64_t i = 0; i < n; ++i) {
            if (pos != gguf_get_tensor_offset(o, i)) die("layout");
            if (isd[i]) { mat m; make(gguf_get_tensor_name(o, i), m); if (m.v.size()*2 != gguf_get_tensor_size(o, i) || fwrite(m.v.data(), 2, m.v.size(), f) != m.v.size()) die("io"); pos += m.v.size()*2; ++nd; }
            else { size_t left = gguf_get_tensor_size(a.g, i); pos += left; fseeko(fa, da + gguf_get_tensor_offset(a.g, i), SEEK_SET);
                while (left) { const size_t k = std::min(left, buf.size()); if (fread(buf.data(), 1, k, fa) != k || fwrite(buf.data(), 1, k, f) != k) die("io"); left -= k; } }
            for (; pos % gguf_get_alignment(o); ++pos) fputc(0, f);
        }
        if (fclose(f)) die("close"); printf("wrote %s, %lld BF16 weights\n", argv[5], (long long) nd); return 0;
    }
    FILE * fp = nullptr; model p; std::vector<std::string> only; const int64_t G = check ? 1 : atoll(mode.c_str());
    if (!check) { if (argc < 6) die("patch file"); p = load(argv[5]); fp = fopen(argv[5], "r+b"); if (!fp) die("patch open"); }
    if (argc > 6) { char * s = argv[6]; for (char * t = strtok(s, ","); t; t = strtok(nullptr, ",")) only.push_back(t); }
    int64_t nd = 0, ng = 0; double worst = 0;
    std::map<std::string, std::vector<double>> st;
    for (int64_t i = 0; i < n; ++i) {
        ggml_tensor * t = ggml_get_tensor(a.ctx, gguf_get_tensor_name(a.g, i)); mat m;
        if (t->type != GGML_TYPE_Q8_0) continue;
        if (!make(t->name, m)) { if (check) printf("not mapped: %s [%lld x %lld]\n", t->name, (long long) t->ne[1], (long long) t->ne[0]); continue; }
        if (m.c != t->ne[0] || m.r != t->ne[1]) die(std::string("shape ") + t->name);
        const int64_t nb = m.c/32; std::vector<blk> q(nb*m.r); std::vector<float> x(m.c*m.r); ggml_bf16_to_fp32_row(m.v.data(), x.data(), x.size());
        ++nd;
        bool sel = only.empty(); for (auto & s : only) sel |= strstr(t->name, s.c_str()) != nullptr;
        const int64_t g = sel && G != 1 ? (G == 0 ? nb : G) : 1; ng += g != 1;
        if (check) {
            fseeko(fa, da + gguf_get_tensor_offset(a.g, i), SEEK_SET); if (fread(q.data(), 34, q.size(), fa) != q.size()) die("io");
            double w = 0; for (size_t b = 0; b < q.size(); ++b) { const float d = ggml_fp16_to_fp32(q[b].d); for (int j = 0; j < 32; ++j) w = fmax(w, fabs(d*q[b].q[j] - x[32*b + j])/fmaxf(d, 1e-12f)); }
            worst = fmax(worst, w); std::vector<blk> r(nb*m.r); size_t same = 0;
            std::vector<double> e(3), G3{1, 8, (double) nb};
            for (int k = 0; k < 3; ++k) { for (int64_t rr = 0; rr < m.r; ++rr) quant(&x[rr*m.c], &r[rr*nb], nb, (int64_t) G3[k]);
                if (k == 0) for (size_t b = 0; b < q.size(); ++b) same += !memcmp(&q[b], &r[b], 34);
                double s = 0, s2 = 0; for (size_t b = 0; b < r.size(); ++b) { const float d = ggml_fp16_to_fp32(r[b].d); for (int j = 0; j < 32; ++j) { const double y = x[32*b + j], z = d*r[b].q[j] - y; s += z*z; s2 += y*y; } } e[k] = s/s2; }
            const std::string key = strncmp(t->name, "blk.", 4) ? t->name : strchr(t->name + 4, '.') + 1; auto & v = st[key]; v.resize(6);
            v[0] += 1; v[1] = fmax(v[1], w); v[2] += (double) same/q.size(); for (int k = 0; k < 3; ++k) v[3 + k] += e[k];
        } else {
            for (int64_t r = 0; r < m.r; ++r) quant(&x[r*m.c], &q[r*nb], nb, g);
            const int64_t id = gguf_find_tensor(p.g, t->name); if (id < 0 || gguf_get_tensor_type(p.g, id) != GGML_TYPE_Q8_0 || gguf_get_tensor_size(p.g, id) != q.size()*34) die(std::string("patch layout ") + t->name);
            fseeko(fp, gguf_get_data_offset(p.g) + gguf_get_tensor_offset(p.g, id), SEEK_SET); if (fwrite(q.data(), 34, q.size(), fp) != q.size()) die("io");
        }
    }
    if (check) for (auto & [k, v] : st) printf("%-28s n=%2.0f max err %.3f steps, identical blocks %6.2f %%, SQNR dB per 32 / 256 / row: %.2f %.2f %.2f\n",
        k.c_str(), v[0], v[1], 100*v[2]/v[0], -10*log10(v[3]/v[0]), -10*log10(v[4]/v[0]), -10*log10(v[5]/v[0]));
    if (fp && fclose(fp)) die("close");
    printf("%lld weights, %lld with G=%s, worst %.3f steps\n", (long long) nd, (long long) ng, mode.c_str(), worst);
}
