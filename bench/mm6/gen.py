import re, subprocess
src=open('gen6.py').read()
src=src[:src.index("x=n.replace")]
exec(src)
x=n.replace('__launch_bounds__(256, 2)','__launch_bounds__(256)') # more registers cannot be had on cc 3.5: check only
z=n.replace('''    } else if (ncols <= 16) {
        KM_TILE(km_narrow, 4);
    } else if (ncols <= 24) {''','''    } else if (ncols <= 16) {
        KM_TILE(km_narrow, 4);
    } else if (ncols <= 20 && type != GGML_TYPE_Q5_K) {
        KM_TILE(km_narrow, 5);
    } else if (ncols <= 24) {''')
assert z!=n
open('../mm6/k.cuh','w').write(h+'#define KM_BM 128\n#define KM_BN 64\n#define KM_KC 32\n'+''.join(f'namespace {a} {{\n{b}}}\n' for a,b in (('od',body(old)),('nw',n),('nx',z))))
b=open('mmid5.cu').read().replace('new5.cuh','k.cuh')
b=b.replace('{kepler_mmid_gemm<T>, nw::kepler_mmid_gemm<T>}','{od::kepler_mmid_gemm<T>, nw::kepler_mmid_gemm<T>, nx::kepler_mmid_gemm<T>}').replace('"new"}; const int nv = 2','"one loop per shape", "17-20 narrow"}; const int nv = 3')
b=b.replace('dim3(v ? (N + 127)/128 : (N + 63)/64, E), v ? 256 : 128','dim3((N + 127)/128, E), 256').replace('dim3((N + 63)/64, E), 128','dim3((N + 127)/128, E), 256')
b=b.replace('{1, 4, 8, 12, 16, 24, 32, 48, 64}','{4, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64}')
open('../mm6/mmid6.cu','w').write(b)
