// Which cells of the sparse attention are missing in VRAM when the K/V lives in host RAM? Replays a dump of bench/qdump.diff.
// g++ -O2 -o slotsim slotsim.cpp; slotsim <dump> [min depth]
// Every new cell is written to its slot (write-through to RAM), a decode miss is read from RAM and put into a slot, a prompt miss goes to a buffer.
//   direct   slot = cell mod W
//   assoc k  set = cell mod (W/k), the least recently used of k entries goes
//   ring+C   the newest W-C cells, plus C slots (4-way) for old ones
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
using std::vector;
struct Assoc {
    int k, sets; vector<int> tag, use;
    Assoc(int W, int k) : k(k), sets(std::max(W/k, 1)), tag(sets*k, -1), use(sets*k, -1) {}
    bool has(int c, int now) { int b = c % sets * k; for (int i = 0; i < k; ++i) if (tag[b+i] == c) { use[b+i] = now; return true; } return false; }
    void put(int c, int now) { int b = c % sets * k, v = 0; for (int i = 0; i < k; ++i) { if (tag[b+i] == c) { v = i; break; } if (use[b+i] < use[b+v]) v = i; } tag[b+v] = c; use[b+v] = now; }
};
struct Rec { int layer, dec, top, off, n; };
int main(int argc, char ** argv) {
    FILE * f = fopen(argv[1], "rb"); int min_top = argc > 2 ? atoi(argv[2]) : 80000; if (!f) return 1;
    vector<int> cells; vector<Rec> R; int h[4], L = 0;
    while (fread(h, 4, 4, f) == 4) { size_t o = cells.size(); cells.resize(o + h[3]); if (fread(&cells[o], 4, h[3], f) != (size_t) h[3]) break; R.push_back({h[0], h[1], h[2], (int) o, h[3]}); L = std::max(L, h[0] + 1); }
    printf("%zu calls, %d layers\n%-26s %10s %10s %8s %8s | %10s %10s\n", R.size(), L, "slots, policy", "decode", "of cells", "p95", "max", "prompt", "of cells");
    for (int W : {16384, 20480, 24576, 32768, 40960, 49152, 57344}) for (int P = 0; P < 7; ++P) {
        const int C = P >= 4 ? (P == 4 ? W/8 : P == 5 ? W/4 : W/2) : 0, k = P >= 4 ? 4 : 1 << P;
        vector<Assoc> A(L, Assoc(C ? C : W, k)); vector<int> top(L, 0), now(L, 0); vector<int> md; double cd = 0, sp = 0, cp = 0; int np = 0;
        for (auto & r : R) {
            auto & a = A[r.layer]; int & t = top[r.layer]; const int n0 = ++now[r.layer];
            if (r.top < t - 2048) { a = Assoc(C ? C : W, k); t = 0; }   // another text
            if (!C) for (int c = t; c < r.top; ++c) a.put(c, n0);
            t = std::max(t, r.top); int miss = 0;
            for (int i = 0; i < r.n; ++i) { int c = cells[r.off + i]; if (C && c >= t - (W - C)) continue; if (a.has(c, n0)) continue; ++miss; if (r.dec) a.put(c, n0); }
            if (r.top < min_top) continue;
            if (r.dec) { md.push_back(miss); cd += r.n; } else { sp += miss; cp += r.n; ++np; }
        }
        double s = 0; for (int m : md) s += m; std::sort(md.begin(), md.end()); char nm[64];
        if (C) snprintf(nm, 64, "%d ring+%d", W, C); else if (k == 1) snprintf(nm, 64, "%d direct", W); else snprintf(nm, 64, "%d assoc %d", W, k);
        if (md.empty()) md.push_back(0);
        printf("%-26s %10.1f %9.1f%% %8d %8d | %10.0f %9.1f%%\n", nm, s/md.size(), 100*s/std::max(cd, 1.), md[md.size()*95/100], md.back(), sp/std::max(np, 1), 100*sp/std::max(cp, 1.));
    }
}
