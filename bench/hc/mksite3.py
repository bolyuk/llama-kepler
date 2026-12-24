# site3.cu: the site kernel for NC tokens as templates <NC, RPW, MINB>, from kepler-gemv.cu of the tree and the driver of siteadr.cu
import sys,re
src=open(sys.argv[1]).read(); drv=open(sys.argv[2]).read(); NC=int(sys.argv[4])
a=src.index('template <int NC>\nstatic __global__ void __launch_bounds__(512, 2) kepler_hc_site_q8r'); e=src.index('\nbool ggml_cuda_kepler_hc_site(',a)
k=src[a:e].replace('template <int NC>\nstatic __global__ void __launch_bounds__(512, 2) kepler_hc_site_q8r','template <int NC, int RPW, int MINB>\nstatic __global__ void __launch_bounds__(512, MINB) hc_site_n').replace('NW = 16, RPW = 2, HC = 4','NW = 16, HC = 4')
head=drv[:drv.index('template <int NC>\nstatic __global__ void __launch_bounds__(512, 2) old_hc_site')]
tail=drv[drv.index('static constexpr int N = 2048, NT = 16, NC = 2;'):].replace('NC = 2;','NC = %d;'%NC)
if NC>2:
    a=tail.index('    if (g.k37) kepler_gemv_q8r_t2<'); b=tail.index('\n',a)
    pf='true' if NC==3 else 'false'
    tail=tail[:a]+'    kepler_gemv_q8r_t2<16, 4, 2, 1, NC, %s, false, true><<<(g.k37 ? 2 : 1)*g.nsm, 512>>>(a);'%pf+tail[b:]
a=tail.index('    for (int r = 0; r < 3; ++r) {\n        rep3("site, before"'); 
tail=tail[:a]+'''    for (int r = 0; r < 2; ++r) {
        rep3("site RPW 2, 2 per SMX", [](int d, int i) { site(hc_site_n<NC, 2, 2>, d, i, 2); });
        rep3("site RPW 1, 2 per SMX", [](int d, int i) { site(hc_site_n<NC, 1, 2>, d, i, 2); });
        rep3("site RPW 2, 1 / 2 per SMX", [](int d, int i) { site(hc_site_n<NC, 2, 1>, d, i, G[d].k37 ? 2 : 1); });
        rep3("site RPW 4, 1 / 2 per SMX", [](int d, int i) { site(hc_site_n<NC, 4, 1>, d, i, G[d].k37 ? 2 : 1); });
        rep3("K40m spills, K40c not", [](int d, int i) { if (G[d].k37) site(hc_site_n<NC, 2, 1>, d, i, 2); else site(hc_site_n<NC, 2, 2>, d, i, 2); });
    }
}
'''
open(sys.argv[3],'w').write(head+k+'\n'+tail)
