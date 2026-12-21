# Patches the uncommitted WIP 0071 (q8r_exact) in kepler-gemv.cu: KG_Q8R_EXACT becomes a bit mask
# (1 exact_xr, 2 exact_t2, 4 exact_t2_nc2, 8 multi_xr, 16 multi_t2_nc2; env "1" = all; unset = KG_Q8R_EXACT_DEFAULT).
# Run on the rig once, then rebuild. Not applied yet (2026-12-21).
import sys
p='/opt/llm/llama.cpp-master/ggml/src/ggml-cuda/kepler-gemv.cu'; s=open(p).read()
def rep(old,new):
    global s
    assert s.count(old)==1, old[:60]; s=s.replace(old,new)
rep('''// KG_Q8R_EXACT=0 disables all three (plus multi-matrix variants below).
// ---------------------------------------------------------------------------
static bool kg_q8r_exact_enabled() {
    static const bool en = [] {
        const char * e = getenv("KG_Q8R_EXACT");
        return e == nullptr || atoi(e) != 0;
    }();
    return en;
}''','''// KG_Q8R_EXACT = bit mask (0 = all off): 1 exact_xr, 2 exact_t2 (hc_down_inject), 4 exact_t2_nc2,
// 8 multi_xr (nt=1), 16 multi_t2_nc2 (nt=2).
// ---------------------------------------------------------------------------
static int kg_q8r_exact_mask() {
    static const int m = [] {
        const char * e = getenv("KG_Q8R_EXACT");
        return e == nullptr ? KG_Q8R_EXACT_DEFAULT : atoi(e) == 1 ? 31 : atoi(e);
    }();
    return m;
}''')
rep('''    if (cfg < 0 && kg_q8r_exact_enabled()) {
        if constexpr (NC == 1) {
            if (a.nb == 64 && !a.fused_out && a.nrows >= 1024) {''','''    if (cfg < 0 && kg_q8r_exact_mask() != 0) {
        const int em = kg_q8r_exact_mask();
        if constexpr (NC == 1) {
            if ((em & 1) && a.nb == 64 && !a.fused_out && a.nrows >= 1024) {''')
rep('''            if (a.nb == 256 && a.nrows >= 128 && a.nrows <= 300) {''','''            if ((em & 2) && a.nb == 256 && a.nrows >= 128 && a.nrows <= 300) {''')
rep('''        } else if constexpr (NC == 2) {
            if (a.nb == 64 && !a.fused_out && a.nrows >= 1024) {
                kepler_gemv_q8r_exact_t2_nc2''','''        } else if constexpr (NC == 2) {
            if ((em & 4) && a.nb == 64 && !a.fused_out && a.nrows >= 1024) {
                kepler_gemv_q8r_exact_t2_nc2''')
rep('''    if (kg_q8r_exact_enabled()) {
        if (nt == 1) {''','''    if (kg_q8r_exact_mask() & 24) {
        const int em = kg_q8r_exact_mask();
        if (nt == 1 && (em & 8)) {''')
rep('''        if (nt == 2) {
            constexpr int RB = 8;''','''        if (nt == 2 && (em & 16)) {
            constexpr int RB = 8;''')
rep('''static int kg_q8r_exact_mask() {''','''#ifndef KG_Q8R_EXACT_DEFAULT
#define KG_Q8R_EXACT_DEFAULT 31
#endif
static int kg_q8r_exact_mask() {''')
open(p,'w').write(s); print("ok")
