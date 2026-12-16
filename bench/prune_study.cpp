// Feasibility of an exact pruned lm_head: q6_K rows, mean-centred, b-bit residual sketches, Cauchy-Schwarz bounds.
// usage: prune_study lmhead.q6k lmx.f32 [nx]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <thread>
#define QK_K 256
struct block_q6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
static float h2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { if (m == 0) f = s << 31; else { e = 127 - 15 + 1; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; f = (s << 31) | (e << 23) | (m << 13); } }
    else if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}
static void deq(const block_q6_K * x, float * y, int nb) {
    for (int i = 0; i < nb; i++) {
        const float d = h2f(x[i].d);
        const uint8_t * ql = x[i].ql; const uint8_t * qh = x[i].qh; const int8_t * sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l/16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1; y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3; y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}
// b-bit uniform symmetric quantizer of v (odd levels +-step/2, +-3step/2 ...), step searched to minimise residual
static float quant_res(const float * v, int K, int bits, float * q) {
    if (bits == 0) { double ss = 0; for (int i = 0; i < K; i++) { q[i] = 0; ss += (double) v[i]*v[i]; } return sqrt(ss); }
    double ss = 0; for (int i = 0; i < K; i++) ss += (double) v[i]*v[i];
    const float sd = sqrt(ss / K);
    const int L = 1 << (bits - 1); // levels per sign
    float best = 1e30f, bstep = sd;
    for (int t = 1; t <= 40; t++) {
        const float step = sd * t * 0.1f * (bits == 1 ? 2.f : 4.f / L);
        double r = 0;
        for (int i = 0; i < K; i++) {
            int k = (int) floorf(fabsf(v[i]) / step); if (k > L - 1) k = L - 1;
            const float lv = (k + 0.5f) * step * (v[i] < 0 ? -1.f : 1.f);
            r += (double) (v[i] - lv)*(v[i] - lv);
        }
        if (r < best) { best = r; bstep = step; }
    }
    for (int i = 0; i < K; i++) {
        int k = (int) floorf(fabsf(v[i]) / bstep); if (k > L - 1) k = L - 1;
        q[i] = (k + 0.5f) * bstep * (v[i] < 0 ? -1.f : 1.f);
    }
    return sqrtf(best);
}
int main(int argc, char ** argv) {
    const int K = 2048, nb = K / QK_K;
    FILE * f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); const long sz = ftell(f); fseek(f, 0, SEEK_SET);
    const int N = sz / (nb * sizeof(block_q6_K));
    std::vector<block_q6_K> W((size_t) N * nb); fread(W.data(), sizeof(block_q6_K), W.size(), f); fclose(f);
    FILE * fx = fopen(argv[2], "rb"); fseek(fx, 0, SEEK_END); const int nall = ftell(fx) / (K*4); fseek(fx, 0, SEEK_SET);
    std::vector<float> Xall((size_t) nall*K); fread(Xall.data(), 4, Xall.size(), fx); fclose(fx);
    const int NX = argc > 3 ? atoi(argv[3]) : 48;
    std::vector<float> X((size_t) NX*K);
    for (int j = 0; j < NX; j++) memcpy(&X[(size_t) j*K], &Xall[(size_t) (j*(long) nall/NX)*K], K*4);
    printf("N=%d rows, %d x vectors (of %d)\n", N, NX, nall);
    // column mean
    std::vector<double> mu_d(K, 0.0); std::vector<float> row(K);
    for (int r = 0; r < N; r++) { deq(&W[(size_t) r*nb], row.data(), nb); for (int i = 0; i < K; i++) mu_d[i] += row[i]; }
    std::vector<float> mu(K); for (int i = 0; i < K; i++) mu[i] = mu_d[i] / N;
    std::vector<float> xn(NX), mux(NX);
    for (int j = 0; j < NX; j++) { double s = 0, m = 0; for (int i = 0; i < K; i++) { s += (double) X[j*K+i]*X[j*K+i]; m += (double) mu[i]*X[j*K+i]; } xn[j] = sqrt(s); mux[j] = m; }
    const int NS = 5; // stages: bits 0 (norm only), 1, 2, 3, 4
    std::vector<float> ex((size_t) NX*N), est((size_t) NS*NX*N), rad((size_t) NS*N);
    auto work = [&](int r0, int r1) {
        std::vector<float> w(K), c(K), q(K);
        for (int r = r0; r < r1; r++) {
            deq(&W[(size_t) r*nb], w.data(), nb);
            for (int i = 0; i < K; i++) c[i] = w[i] - mu[i];
            for (int j = 0; j < NX; j++) { double s = 0; const float * x = &X[(size_t) j*K]; for (int i = 0; i < K; i++) s += w[i]*x[i]; ex[(size_t) j*N + r] = s; }
            for (int s = 0; s < NS; s++) {
                rad[(size_t) s*N + r] = quant_res(c.data(), K, s, q.data());
                for (int j = 0; j < NX; j++) { double a = 0; const float * x = &X[(size_t) j*K]; for (int i = 0; i < K; i++) a += q[i]*x[i]; est[((size_t) s*NX + j)*N + r] = a + mux[j]; }
            }
        }
    };
    const int nt = 2; std::vector<std::thread> th;
    for (int t = 0; t < nt; t++) th.emplace_back(work, (long) N*t/nt, (long) N*(t+1)/nt);
    for (auto & t : th) t.join();
    const int Ks[] = {1, 10, 40, 64};
    for (int kk : Ks) {
        printf("K=%d\n", kk);
        for (int s = 0; s < NS; s++) {
            std::vector<long> surv(NX), survx(NX);
            for (int j = 0; j < NX; j++) {
                const float * e = &est[((size_t) s*NX + j)*N]; const float * ra = &rad[(size_t) s*N];
                std::vector<float> lo(N); for (int r = 0; r < N; r++) lo[r] = e[r] - ra[r]*xn[j];
                std::nth_element(lo.begin(), lo.begin() + (kk-1), lo.end(), std::greater<float>());
                const float tau = lo[kk-1];
                std::vector<float> exs(ex.begin() + (size_t) j*N, ex.begin() + (size_t) (j+1)*N);
                std::nth_element(exs.begin(), exs.begin() + (kk-1), exs.end(), std::greater<float>());
                const float tex = exs[kk-1];
                long c1 = 0, c2 = 0;
                for (int r = 0; r < N; r++) { const float up = e[r] + ra[r]*xn[j]; c1 += up >= tau; c2 += up >= tex; }
                surv[j] = c1; survx[j] = c2;
            }
            std::sort(surv.begin(), surv.end()); std::sort(survx.begin(), survx.end());
            printf("  bits %d: survivors (thr = K-th lower bound) median %ld p90 %ld max %ld | (thr = exact K-th) median %ld max %ld\n",
                   s, surv[NX/2], surv[NX*9/10], surv[NX-1], survx[NX/2], survx[NX-1]);
        }
    }
    // stats: logit gap and norms
    double rr[NS] = {}; for (int s = 0; s < NS; s++) { for (int r = 0; r < N; r++) rr[s] += rad[(size_t) s*N + r]; rr[s] /= N; }
    printf("mean residual norm per stage:"); for (int s = 0; s < NS; s++) printf(" %.4f", rr[s]); printf("; mean |x| %.3f\n", xn[0]);
    for (int j = 0; j < 3; j++) { std::vector<float> exs(ex.begin() + (size_t) j*N, ex.begin() + (size_t) (j+1)*N); std::sort(exs.begin(), exs.end(), std::greater<float>());
        printf("x%d: top1 %.2f top10 %.2f top40 %.2f top1000 %.2f median %.2f\n", j, exs[0], exs[9], exs[39], exs[999], exs[N/2]); }
}
