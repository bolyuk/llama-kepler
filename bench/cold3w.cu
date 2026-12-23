// GDN (replay + prologue + epilogue, 16 heads per card), ssm_conv_state and hc_post + norm with warm and cold instruction caches.
#include "cold.cuh"
#include "gated_delta_net.cu"
static float * S, * B, * D; static int32_t * NR; static unsigned * C1, * C2;
template <typename F> static void rep(const char * n, F f) { 
    CK(cudaMemset(S, 0, 40 << 20)); CK(cudaMemset(D, 0, 1 << 20)); f(0); f(0); std::vector<unsigned> h((1 << 18) + 16*128*128); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(), D, 1 << 20, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h.data() + (1 << 18), S, 16*128*128*4, cudaMemcpyDeviceToHost));
    unsigned long long m = 1469598103934665603ull; for (unsigned v : h) { m ^= v; m *= 1099511628211ull; }
    int occ = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gated_delta_net_cuda<128, false, false, true, CPW, true>, 128, 0);
    printf("  %-26s warm %6.2f  cold %6.2f us  out %016llx  blocks/SMX %d\n", n, cold_tm(f, 100), cold_time(f), m, occ); fflush(stdout); }
static gdn_replay_args ra() {
    gdn_replay_args r = {}; const int H = 16, HK = 8;
    r.pk = B; r.pv = B + 65536; r.pgb = B + 131072; r.n_rep = NR; r.sk1 = 128; r.sk2 = 128*HK; r.sk3 = r.sk2*4; r.sv1 = 128; r.sv2 = 128*H; r.sv3 = r.sv2*4; r.sg1 = 1; r.sg2 = H; r.sg3 = H*8; r.n_pend = 2; r.keep = false;
    r.st[0] = B; r.st[1] = B + 65536; r.st[2] = B + 131072; r.st[3] = B + 131072 + 2*H; r.st2[0] = 128*HK; r.st2[1] = 128*H; r.st2[2] = r.st2[3] = H; r.st_cnt = C1;
    r.eps = 1e-6f; r.qk_scale = 1.0f; r.dt = B + 200000; r.a = B + 200100; r.ep_out = D + 65536; r.ep_w = B + 200200; r.ep_z = B + 210000; r.ez1 = 128; r.ez2 = 128*H; r.ez3 = r.ez2*2; r.ep_eps = 1e-6f; r.ep_cnt = C2;
    return r;
}
int main() {
    srand(1); cold_init(); std::vector<float> x(1 << 18); for (auto & v : x) v = (rand()/(float) RAND_MAX*2 - 1)*0.1f;
    CK(cudaMalloc(&B, x.size()*4)); CK(cudaMemcpy(B, x.data(), x.size()*4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&S, 40 << 20)); CK(cudaMemset(S, 0, 40 << 20)); CK(cudaMalloc(&D, 1 << 20));
    CK(cudaMalloc(&NR, 64)); CK(cudaMalloc(&C1, 4096)); CK(cudaMemset(C1, 0, 4096)); CK(cudaMalloc(&C2, 4096)); CK(cudaMemset(C2, 0, 4096));
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("%s\n", p.name);
    const uint3 m8 = init_fastdiv_values(8), m1 = init_fastdiv_values(1);
    for (int np = 0; np <= 2; ++np) {
        std::vector<int> nr(16, np); CK(cudaMemcpy(NR, nr.data(), 64, cudaMemcpyHostToDevice)); char n[64]; snprintf(n, 64, "gdn 2 new, %d pending", np);
        rep(n, [&](int i) { const gdn_replay_args r = ra(); float * st = S + (size_t) (i % 30)*16*128*128; const float * q = B + 220000;
            gated_delta_net_cuda<128, false, false, true, CPW, true><<<dim3(16, 1, 32/CPW), dim3(32, 4, 1)>>>(q, q + 1024, B + 230016, B + 240000, B + 240032, st, D, st, (int64_t) 16, (int64_t) 2, (int64_t) 1,
                (int64_t) 128, (int64_t) 2048, (int64_t) 4096, (int64_t) 128, (int64_t) 2048, (int64_t) 4096, (int64_t) 1, (int64_t) 16, (int64_t) 32, m8, m1, 0.088f, (int64_t) 0, 1, r); });
    }
}
