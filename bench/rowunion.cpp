// Overlap of the cell lists of neighbouring queries in prompt batches. usage: rowunion <dump>
// dump = records of (int64 cap+1, int64 tokens, int32[tokens][cap+1]), the last value of a row is its length; 10 records (layers) per batch.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>
int main(int, char ** v) {
    FILE * f = fopen(v[1], "rb"); int64_t d[2]; const int G[] = {2, 4, 8, 16, 32, 64, 256, 1024}; int rec = 0; double sum[8] = {}, worst[8] = {}, cells = 0; int top = 0;
    while (f && fread(d, 8, 2, f) == 2) {
        const int c = d[0], t = d[1]; std::vector<int> r((size_t) c*t); if (fread(r.data(), 4, r.size(), f) != r.size()) break;
        double n = 0; for (int i = 0; i < t; ++i) n += r[(size_t) i*c + c - 1]; n /= t; cells += n/10;
        for (int g = 0; g < 8; ++g) { std::vector<int> seen(1 << 18, -1); int64_t u = 0;
            for (int i = 0; i < t; ++i) for (int j = 0; j < r[(size_t) i*c + c - 1]; ++j) { const int x = r[(size_t) i*c + j]; top = std::max(top, x + 1); if (seen[x] != i/G[g]) { seen[x] = i/G[g]; ++u; } }
            const double q = u/(double) ((t + G[g] - 1)/G[g])/n; sum[g] += q/10; worst[g] = std::max(worst[g], q); }
        if (++rec % 10 == 0) { printf("batch %d: %.0f of %d cells per query; union / one query for 2 4 8 16 32 64 256 1024 tokens:", rec/10, cells, top); for (double x : sum) printf(" %.2f", x);
            printf("; worst layer:"); for (double x : worst) printf(" %.2f", x); puts(""); std::fill(sum, sum + 8, 0.); std::fill(worst, worst + 8, 0.); cells = 0; }
    }
}
