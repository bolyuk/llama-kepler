import sys, re
p = sys.argv[1]
s = open(p).read()

def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:80], n)
    s = s.replace(old, new)

# 1. helper before preferred_type
rep("// the output type of the cuBLAS GEMM for a compute type",
"""// Kepler (NVIDIA cc < 5.0): cuBLAS has no cublasGemm*Ex there (CUBLAS_STATUS_ARCH_MISMATCH), only the typed GEMMs
static bool ggml_cuda_cublas_ex_available(const int cc) {
    return !GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= 500;
}

// the output type of the cuBLAS GEMM for a compute type""")

# 2. force F32 compute on Kepler (after env override)
rep("""    // if the GEMM writes another type than dst, it writes a temporary tensor that is then converted into dst;""",
"""    if (!ggml_cuda_cublas_ex_available(cc)) {
        compute_type = GGML_TYPE_F32; // only the typed SGEMMs work on Kepler
    }

    // if the GEMM writes another type than dst, it writes a temporary tensor that is then converted into dst;""")

# 3. strided batched
old_sb = """        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));"""
new_sb = """        bool done = false;
        if constexpr (compute_type == GGML_TYPE_F32) {
            if (!ggml_cuda_cublas_ex_available(ggml_cuda_info().devices[ctx.device].cc)) {
                GGML_ASSERT(dst->type == GGML_TYPE_F32);
                CUBLAS_CHECK(
                cublasSgemmStridedBatched(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                        ne01, ne11, ne10,
                        (const float *) alpha, (const float *) src0_ptr, s01, sma,
                                               (const float *) src1_ptr, s11, smb,
                        (const float *) beta,  (float       *)  dst_ptr, ldc, ne1*ldc,
                        ne12*ne13));
                done = true;
            }
        }
        if (!done) {
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }"""
rep(old_sb, new_sb)

# 4. batched (pointer arrays)
old_b = """        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,"""
new_b = """        bool done = false;
        if constexpr (compute_type == GGML_TYPE_F32) {
            if (!ggml_cuda_cublas_ex_available(ggml_cuda_info().devices[ctx.device].cc)) {
                GGML_ASSERT(dst->type == GGML_TYPE_F32);
                CUBLAS_CHECK(
                cublasSgemmBatched(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                        ne01, ne11, ne10,
                        (const float *) alpha, (const float **) (ptrs_src.get() + 0*ne23), s01,
                                               (const float **) (ptrs_src.get() + 1*ne23), s11,
                        (const float *) beta,  (      float **) (ptrs_dst.get() + 0*ne23), ldc,
                        ne23));
                done = true;
            }
        }
        if (!done)
        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,"""
rep(old_b, new_b)
open(p, "w").write(s)
print("patched")
