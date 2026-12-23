p='ggml/src/ggml-cuda/ggml-cuda.cu'; s=open(p).read()
a='static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph'
i=s.rindex(a)
s=s[:i]+'''// KG_NODE_HASH=<prefix>: hash of the output of every (last fused) node -> <prefix>-<device>.txt. CUDA graphs and KG_AR_DEFER must be off.
static void kg_node_hash(ggml_backend_cuda_context * ctx, const ggml_tensor * first, const ggml_tensor * t, int skip) {
    static const char * pre = getenv("KG_NODE_HASH");
    if (pre == nullptr) {
        return;
    }
    static FILE * f[8] = {};
    if (f[ctx->device] == nullptr) {
        f[ctx->device] = fopen((std::string(pre) + "-" + std::to_string(ctx->device) + ".txt").c_str(), "w");
    }
    const size_t n = std::min<size_t>(ggml_nbytes(t), 1 << 22);
    std::vector<uint32_t> h(n/4 + 1, 0);
    CUDA_CHECK(cudaMemcpyAsync(h.data(), t->data, n, cudaMemcpyDeviceToHost, ctx->stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
    uint64_t m = 1469598103934665603ull;
    for (uint32_t v : h) { m ^= v; m *= 1099511628211ull; }
    fprintf(f[ctx->device], "%s %s +%d %s %s [%d %d %d] %016llx\\n", ggml_op_name(first->op), first->name, skip, ggml_op_name(t->op), t->name,
            (int) t->ne[0], (int) t->ne[1], (int) t->ne[2], (unsigned long long) m);
    fflush(f[ctx->device]);
}

'''+s[i:]
b='''                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG'''
assert s.count(b)==1
s=s.replace(b,'''                    kg_node_hash(cuda_ctx, node, cgraph->nodes[i + nodes_to_skip], nodes_to_skip);
'''+b)
c='''                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
'''
assert s.count(c)==1
s=s.replace(c,c+'''                kg_node_hash(cuda_ctx, node, node, 0);
''')
open(p,'w').write(s)
