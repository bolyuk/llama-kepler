cd /opt/llm/llama.cpp-master; export PATH=/opt/llm/cuda-11.8/bin:$PATH; cp ggml/src/ggml-cuda/fusion.cu /tmp/fusion.bak
python3 - <<'P'
import re
p='ggml/src/ggml-cuda/fusion.cu'; s=open(p).read()
for name in ('static bool ggml_cuda_match_kepler_mm_scale_silu(','static int ggml_cuda_match_hc_up_pre(','static int ggml_cuda_try_fuse_hc_site(','static int ggml_cuda_try_fuse_hc_post_norm('):
    i=s.index('\n'+name); 
    while s[s.index(')',i):s.index(')',i)+3].strip().startswith(');'): i=s.index('\n'+name,i+1)
    e=s.index('\n}\n',i); b=s[i:e]
    b=re.sub(r'return (0|false);',lambda m:'return kg_why(%s, __LINE__);'%m.group(1),b); s=s[:i]+b+s[e:]
s=s.replace('static bool ggml_cuda_match_kepler_mm_scale_silu(','''static char g_why[256]; static int kg_why(int v, int line) { snprintf(g_why + strlen(g_why), 250 - strlen(g_why) > 8 ? 8 : 0, " %d", line); return v; }
static bool ggml_cuda_match_kepler_mm_scale_silu(''',1)
a='                    const int n_ar ='
open(p,'w').write(s)
m=re.search(r'\nint ggml_cuda_try_fuse_pending_ar\(.*?\n}\n',s,re.S); b=m.group(0); print(b)
b2=b.replace('{\n','{\n    g_why[0] = 0;\n',1)
b2=b2.replace('return enabled ? ggml_cuda_try_fuse_hc_post_norm(cuda_ctx, cgraph, i, true) : 0;','{ const int r_ = ggml_cuda_try_fuse_hc_post_norm(cuda_ctx, cgraph, i, true); if (getenv("KG_DBG")) { fprintf(stderr, "PAR dev %d node %s ne %d %d %d -> %d why%s\\n", cuda_ctx->device, cgraph->nodes[i]->name, (int) cgraph->nodes[i]->ne[0], (int) cgraph->nodes[i]->ne[1], (int) cgraph->nodes[i]->ne[2], r_, g_why); } return r_; }'); assert 'PAR' in b2
s=s.replace(b,b2); open(p,'w').write(s)
P
cmake --build build-rig --target llama-server -j 4 2>&1 | grep -E " error|rror:|Built target llama-server$"
C=/opt/llm/cuda-11.8; U=http://127.0.0.1:8099
env KG_DBG=1 CUDA_DEVICE_ORDER=PCI_BUS_ID GGML_CUDA_GRAPHS_PRE_VOLTA=1 KG_XR=0 KG_MTP_SKETCH=1 KG_Q8R_EXACT=0 LD_LIBRARY_PATH=$PWD/build-rig/bin:$C/targets/x86_64-linux/lib timeout -s KILL 300 build-rig/bin/llama-server -m /opt/llm/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf -ot per_layer_token_embd=CPU -ngl 99 -fa 1 -sm tensor -ts 50/50 -ctk q8_0 -ctv q8_0 -c 8192 -ub 1024 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -np 1 --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8099 > /tmp/dbg.log 2>&1 &
pid=$!; for i in $(seq 1 200); do curl -sf $U/health >/dev/null && break; sleep 1; done
curl -s $U/completion -d '{"prompt":"Hello, my name is","n_predict":40,"temperature":0}' | cut -c1-100; kill $pid; wait $pid 2>/dev/null
grep -a "PAR dev 1" /tmp/dbg.log | sed -E "s/node_[0-9]+//" | sort | uniq -c | sort -rn; grep -a "SITE dev 1" /tmp/dbg.log | wc -l; cp ggml/src/ggml-cuda/fusion.cu /tmp/fusion.dbg
cp /tmp/fusion.bak ggml/src/ggml-cuda/fusion.cu; echo QDONE
