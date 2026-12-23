import sys
p=sys.argv[1]; s=open(p).read()
a='''    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    kepler_qsa_pp_q8_0<<<'''
assert s.count(a)==1
s=s.replace(a,'''    if (const char * f = getenv("KG_DUMP_ROWS")) { // DIAG
        static int call = 0;
        if (ggml_cuda_get_device() == 0 && Q->ne[3] == 1024 && (call++/10) % 8 == 7) {
            std::vector<char> h(ggml_nbytes(rows));
            cudaStreamSynchronize(ctx.stream());
            cudaMemcpy(h.data(), rows->data, h.size(), cudaMemcpyDeviceToHost);
            if (FILE * o = fopen(f, "ab")) { int64_t d[2] = {rows->ne[0], Q->ne[3]}; fwrite(d, 8, 2, o); fwrite(h.data(), 1, h.size(), o); fclose(o); }
        }
    }
'''+a).replace('#include <cstdlib>','#include <cstdlib>\n#include <cstdio>\n#include <vector>')
open(p,'w').write(s)
