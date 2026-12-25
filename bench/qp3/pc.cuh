static __global__ void __launch_bounds__(32*KQ_NH/KQ_HW, 8) qsa_c(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const int * __restrict__ rows, float * __restrict__ dst, const float scale, const int cap, const int n_kv_head,
        const int64_t nb02, const int64_t nb03, const int64_t nb11, const int64_t nb12, const int64_t nb21, const int64_t nb22) {
    constexpr int NT = 32*KQ_NH/KQ_HW;
    constexpr int NS = KQ_KB*KQ_HW;

    __shared__ float A[KQ_NH][KQ_D];             // scaled Q
    __shared__ float P[KQ_NH/4][KQ_NB][4];       // scores, then probabilities
    __shared__ int   R[KQ_NH/4][2][KQ_NB];       // byte offsets of the cells of this batch and the next one

    const int lane  = threadIdx.x & 31;
    const int hg    = threadIdx.x >> 5;
    const int token = blockIdx.x / n_kv_head;
    const int kvh   = blockIdx.x - token*n_kv_head;

    Q    += token*nb03 + kvh*KQ_NH*nb02;
    K    += kvh*nb12;
    V    += kvh*nb22;
    rows += (int64_t) token*(cap + 1);
    dst  += (int64_t) blockIdx.x*KQ_NH*KQ_D;

    for (int i = threadIdx.x; i < KQ_NH*KQ_D/4; i += NT) {
        float4 q = __ldg((const float4 *) (Q + (i/(KQ_D/4))*nb02) + i % (KQ_D/4));
        q.x *= scale; q.y *= scale; q.z *= scale; q.w *= scale;
        ((float4 *) A)[i] = q;
    }
    const int n = rows[cap];
    R[hg][0][lane] = rows[min(lane, n - 1)]*(int) nb11;
    __syncthreads();

    const int sel = ((lane >> 2) & 1) ? 0x3210 : 0x5432;

    float acc[KQ_HW][8];
    float mx[KQ_HW];
    float sm[KQ_HW];
#pragma unroll
    for (int h = 0; h < KQ_HW; ++h) {
        mx[h] = -1e30f;
        sm[h] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[h][i] = 0.0f;
        }
    }

    // the cells are loaded one group of KQ_KB ahead, into the registers that the decoded cell leaves; after the last keys of a batch
    // come its first values, after the last values the first keys of the next batch
    uint32_t w0[KQ_KB], w1[KQ_KB], w2[KQ_KB];
    float d[KQ_KB];
#pragma unroll
    for (int k = 0; k < KQ_KB; ++k) {
        kq_load(K + R[hg][0][k], lane, w0[k], w1[k], w2[k], d[k]);
    }
    int cur = 0; // flips between 0 and KQ_NB
    int * GR = R[hg][0];
    for (int k0 = 0; k0 < n; k0 += KQ_NB, cur ^= KQ_NB) {
        {
            float q[KQ_HW][8];
#pragma unroll
            for (int h = 0; h < KQ_HW; ++h) {
                const float4 * qp = (const float4 *) &A[hg*KQ_HW + h][lane*8];
                const float4 a = qp[0];
                const float4 b = qp[1];
                q[h][0] = a.x; q[h][1] = a.y; q[h][2] = a.z; q[h][3] = a.w;
                q[h][4] = b.x; q[h][5] = b.y; q[h][6] = b.z; q[h][7] = b.w;
            }
            for (int k1 = 0; k1 < KQ_NB; k1 += KQ_KB) {
                float s[NS];
                const char * base = k1 + KQ_KB < KQ_NB ? K : V;
                const int * off = GR + (k1 + KQ_KB < KQ_NB ? cur + k1 + KQ_KB : cur);
#pragma unroll
                for (int k = 0; k < KQ_KB; ++k) {
                    float x[8];
                    kq_decode(x, w0[k], w1[k], w2[k], d[k], sel);
                    kq_load(base + off[k], lane, w0[k], w1[k], w2[k], d[k]);
#pragma unroll
                    for (int h = 0; h < KQ_HW; ++h) {
                        float t = q[h][0]*x[0];
#pragma unroll
                        for (int i = 1; i < 8; ++i) {
                            t += q[h][i]*x[i];
                        }
                        s[k*KQ_HW + h] = t;
                    }
                }
                kq_scatter<NS/2>(s, lane);
#pragma unroll
                for (int o = NS; o < 32; o <<= 1) {
                    s[0] += __shfl_xor(s[0], o);
                }
                if (lane < NS) {
                    P[hg][k1 + lane/KQ_HW][lane % KQ_HW] = s[0];
                }
            }
        }
        const int next = __ldg(rows + min(k0 + KQ_NB + lane, n - 1));
        // softmax over the batch, one cell per lane
        {
            const float4 v4 = *(const float4 *) P[hg][lane];
            float v[4] = { v4.x, v4.y, v4.z, v4.w };
            const bool live = k0 + lane < n;
#pragma unroll
            for (int h = 0; h < KQ_HW; ++h) {
                float m = live ? v[h] : -1e30f;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    m = fmaxf(m, __shfl_xor(m, o));
                }
                m = fmaxf(m, mx[h]);
                const float r = expf(mx[h] - m);
                mx[h] = m;
                float p = live ? expf(v[h] - m) : 0.0f;
                v[h] = p;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    p += __shfl_xor(p, o);
                }
                sm[h] = sm[h]*r + p;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[h][i] *= r;
                }
            }
            *(float4 *) P[hg][lane] = make_float4(v[0], v[1], v[2], v[3]);
        }
        GR[(cur ^ KQ_NB) + lane] = next*(int) nb11;
        for (int k1 = 0; k1 < KQ_NB && k0 + k1 < n; k1 += KQ_KB) {
            const bool same = k1 + KQ_KB < KQ_NB;
            const char * base = same ? V : K;
            const int * off = GR + (same ? cur + k1 + KQ_KB : cur ^ KQ_NB);
#pragma unroll
            for (int k = 0; k < KQ_KB; ++k) {
                float x[8];
                kq_decode(x, w0[k], w1[k], w2[k], d[k], sel);
                kq_load(base + off[k], lane, w0[k], w1[k], w2[k], d[k]);
                const float4 p = *(const float4 *) P[hg][k1 + k];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[0][i] += p.x*x[i];
                    acc[1][i] += p.y*x[i];
                    acc[2][i] += p.z*x[i];
                    acc[3][i] += p.w*x[i];
                }
            }
        }
    }

    // 2 float4 per lane and head
    dst += hg*KQ_HW*KQ_D;
#pragma unroll
    for (int h = 0; h < KQ_HW; ++h) {
        const float f = 1.0f/sm[h];
        float4 * o = (float4 *) (dst + h*KQ_D + lane*8);
        o[0] = make_float4(acc[h][0]*f, acc[h][1]*f, acc[h][2]*f, acc[h][3]*f);
        o[1] = make_float4(acc[h][4]*f, acc[h][5]*f, acc[h][6]*f, acc[h][7]*f);
    }
}

