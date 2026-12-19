#include "internal/fast_math.h"

static inline float tkv_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000U) << 16;
    uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            int32_t e = -14 + 127;
            while ((mant & 0x400U) == 0) { mant <<= 1; e--; }
            bits = sign | ((uint32_t)e << 23) | ((mant & 0x3FFU) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp - 15U + 127U) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

void gather_block_quant_forward(const Tensor* weight_or_bquant, const Tensor* scales,
                                const Tensor* zero_points, const Tensor* indices,
                                Tensor* output, int K, int block_size, int bits) {
    if (!weight_or_bquant || !indices || !output) return;
    if (!weight_or_bquant->data || !indices->data || !output->data || K <= 0) return;
    int vocab = weight_or_bquant->shape[0];
    if (vocab <= 0 || output->size != indices->size * (size_t)K) return;
    size_t n_idx = indices->size;
    int out_f32 = (output->dtype == DTYPE_FLOAT32);

    if (bits == 16) {
        int is_f16 = (weight_or_bquant->dtype == DTYPE_FLOAT16);
        int is_bf16 = (weight_or_bquant->dtype == DTYPE_BFLOAT16);
        const uint16_t* wp16 = (const uint16_t*)weight_or_bquant->data;
        #pragma omp parallel for if(n_idx * (size_t)K >= TENSOR_OMP_THRESHOLD)
        for (size_t i = 0; i < n_idx; ++i) {
            int64_t idx = get_value_as_int64(indices, i);
            if (idx < 0) idx += vocab;
            size_t dst_off = i * (size_t)K;
            if (idx < 0 || idx >= vocab) {
                for (int k = 0; k < K; ++k) set_tensor_value_from_float(output, dst_off + (size_t)k, 0.0);
                continue;
            }
            size_t src_off = (size_t)idx * (size_t)K;
            if (out_f32 && is_f16) {
                float* op = (float*)output->data + dst_off;
                for (int k = 0; k < K; ++k) op[k] = tkv_f16_to_f32(wp16[src_off + (size_t)k]);
            } else if (out_f32 && is_bf16) {
                float* op = (float*)output->data + dst_off;
                for (int k = 0; k < K; ++k) {
                    uint32_t b32 = ((uint32_t)wp16[src_off + (size_t)k]) << 16;
                    memcpy(&op[k], &b32, sizeof(float));
                }
            } else {
                for (int k = 0; k < K; ++k) {
                    set_tensor_value_from_float(output, dst_off + (size_t)k, get_value_as_double(weight_or_bquant, src_off + (size_t)k));
                }
            }
        }
        return;
    }

    if ((bits != 4 && bits != 8) || block_size <= 0 || !scales || !scales->data) return;
    int n_blocks = (K + block_size - 1) / block_size;
    int blob_sz = (bits == 4) ? ((block_size + 1) / 2) : block_size;
    const uint8_t* qp = (const uint8_t*)weight_or_bquant->data;
    int sc_f32 = (scales->dtype == DTYPE_FLOAT32);
    int sc_f16 = (scales->dtype == DTYPE_FLOAT16);
    int has_zp = (zero_points && zero_points->data && zero_points->size > 0);
    int zp_packed4 = (bits == 4 && has_zp && zero_points->dtype == DTYPE_UINT8 &&
                      zero_points->size == (size_t)vocab * (size_t)((n_blocks + 1) / 2) &&
                      zero_points->size != (size_t)vocab * (size_t)n_blocks);
    float def_zp = (bits == 4) ? 8.0f : 128.0f;

    #pragma omp parallel for if(n_idx * (size_t)K >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n_idx; ++i) {
        int64_t idx = get_value_as_int64(indices, i);
        if (idx < 0) idx += vocab;
        size_t dst_off = i * (size_t)K;
        if (idx < 0 || idx >= vocab) {
            for (int k = 0; k < K; ++k) set_tensor_value_from_float(output, dst_off + (size_t)k, 0.0);
            continue;
        }
        const uint8_t* q_row = qp + (size_t)idx * (size_t)n_blocks * (size_t)blob_sz;
        size_t sc_row = (size_t)idx * (size_t)n_blocks;
        for (int blk = 0; blk < n_blocks; ++blk) {
            float sc = sc_f32 ? ((const float*)scales->data)[sc_row + (size_t)blk]
                              : (sc_f16 ? tkv_f16_to_f32(((const uint16_t*)scales->data)[sc_row + (size_t)blk])
                                        : (float)get_value_as_double(scales, sc_row + (size_t)blk));
            float zv = def_zp;
            if (has_zp) {
                if (zp_packed4) {
                    uint8_t zb = ((const uint8_t*)zero_points->data)[(size_t)idx * (size_t)((n_blocks + 1) / 2) + (size_t)(blk / 2)];
                    zv = (float)((blk & 1) ? ((zb >> 4) & 0x0F) : (zb & 0x0F));
                } else {
                    zv = (float)get_value_as_double(zero_points, sc_row + (size_t)blk);
                }
            }
            int k0 = blk * block_size;
            int kend = (k0 + block_size <= K) ? (k0 + block_size) : K;
            const uint8_t* qb = q_row + (size_t)blk * (size_t)blob_sz;
            for (int k = k0; k < kend; ++k) {
                int off = k - k0;
                uint8_t qv = (bits == 4) ? ((off & 1) ? ((qb[off >> 1] >> 4) & 0x0F) : (qb[off >> 1] & 0x0F)) : qb[off];
                float val = ((float)qv - zv) * sc;
                if (out_f32) ((float*)output->data)[dst_off + (size_t)k] = val;
                else set_tensor_value_from_float(output, dst_off + (size_t)k, (double)val);
            }
        }
    }
}

TENSOR_TARGET_CLONES
static float tkv_dot_f32_f32(const float* __restrict a, const float* __restrict b, int K) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += a[k] * b[k];
    return acc;
}

void matmul_transb_forward(const Tensor* A, const Tensor* B_nk, const Tensor* bias, Tensor* Y) {
    if (!A || !B_nk || !Y || !A->data || !B_nk->data || !Y->data) return;
    if (A->ndim < 2 || B_nk->ndim != 2 || Y->ndim < 2) return;
    int K = A->shape[A->ndim - 1];
    int N = B_nk->shape[0];
    if (K <= 0 || N <= 0 || B_nk->shape[1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = A->size / (size_t)K;
    if (Y->size != M * (size_t)N) return;
    int a_f32 = (A->dtype == DTYPE_FLOAT32);
    int b_f16 = (B_nk->dtype == DTYPE_FLOAT16);
    int b_f32 = (B_nk->dtype == DTYPE_FLOAT32);
    int y_f32 = (Y->dtype == DTYPE_FLOAT32);
    int has_b = (bias && bias->data && bias->size >= (size_t)N);

    #pragma omp parallel for collapse(2) if(M * (size_t)N * (size_t)K >= TENSOR_OMP_THRESHOLD * 4)
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            if (a_f32 && b_f32) {
                acc = tkv_dot_f32_f32((const float*)A->data + m * (size_t)K, (const float*)B_nk->data + (size_t)n * (size_t)K, K);
            } else if (a_f32 && b_f16) {
                const float* ap = (const float*)A->data + m * (size_t)K;
                const uint16_t* bp = (const uint16_t*)B_nk->data + (size_t)n * (size_t)K;
                for (int k = 0; k < K; ++k) acc += ap[k] * tkv_f16_to_f32(bp[k]);
            } else {
                size_t ao = m * (size_t)K, bo = (size_t)n * (size_t)K;
                for (int k = 0; k < K; ++k) acc += (float)(get_value_as_double(A, ao + (size_t)k) * get_value_as_double(B_nk, bo + (size_t)k));
            }
            if (has_b) acc += (bias->dtype == DTYPE_FLOAT32) ? ((const float*)bias->data)[n] : (float)get_value_as_double(bias, (size_t)n);
            if (y_f32) ((float*)Y->data)[m * (size_t)N + (size_t)n] = acc;
            else set_tensor_value_from_float(Y, m * (size_t)N + (size_t)n, (double)acc);
        }
    }
}

static void tkv_quant_append_i8_strided(
    const Tensor* past_q, const Tensor* past_s, const Tensor* cur_f,
    Tensor* pres_q, Tensor* pres_s,
    int rank, int B, int kv_h, int past_seq, int cur_seq, int dim, int seq_stride, int past_stride
) {
    int8_t* dst_q = (int8_t*)pres_q->data;
    float* dst_s = (float*)pres_s->data;
    const int8_t* pq = (past_q && past_q->data) ? (const int8_t*)past_q->data : NULL;
    const float* ps = (past_s && past_s->data) ? (const float*)past_s->data : NULL;
    int cur_f32 = (cur_f->dtype == DTYPE_FLOAT32);
    int in_place = (pq == dst_q && ps == dst_s && seq_stride == past_stride);

    #pragma omp parallel for collapse(2) if((size_t)B * (size_t)kv_h * (size_t)(in_place ? cur_seq : (past_seq + cur_seq)) * (size_t)dim >= TENSOR_OMP_THRESHOLD)
    for (int b = 0; b < B; ++b) {
        for (int kh = 0; kh < kv_h; ++kh) {
            size_t hb_dst = ((size_t)b * (size_t)kv_h + (size_t)kh) * (size_t)seq_stride;
            if (!in_place && past_seq > 0 && pq && ps) {
                size_t hb_src = ((size_t)b * (size_t)kv_h + (size_t)kh) * (size_t)past_stride;
                memcpy(dst_q + hb_dst * (size_t)dim, pq + hb_src * (size_t)dim, (size_t)past_seq * (size_t)dim);
                memcpy(dst_s + hb_dst, ps + hb_src, (size_t)past_seq * sizeof(float));
            }
            for (int s = 0; s < cur_seq; ++s) {
                size_t src_off = (rank == 4)
                    ? ((((size_t)b * (size_t)kv_h + (size_t)kh) * (size_t)cur_seq + (size_t)s) * (size_t)dim)
                    : ((((size_t)b * (size_t)cur_seq + (size_t)s) * (size_t)kv_h + (size_t)kh) * (size_t)dim);
                float amax = 0.0f;
                for (int d = 0; d < dim; ++d) {
                    float v = cur_f32 ? ((const float*)cur_f->data)[src_off + (size_t)d] : (float)get_value_as_double(cur_f, src_off + (size_t)d);
                    float av = fabsf(v);
                    if (av > amax) amax = av;
                }
                float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
                float inv = 1.0f / sc;
                dst_s[hb_dst + (size_t)(past_seq + s)] = sc;
                int8_t* qrow = dst_q + (hb_dst + (size_t)(past_seq + s)) * (size_t)dim;
                for (int d = 0; d < dim; ++d) {
                    float v = cur_f32 ? ((const float*)cur_f->data)[src_off + (size_t)d] : (float)get_value_as_double(cur_f, src_off + (size_t)d);
                    int q = (int)lrintf(v * inv);
                    qrow[d] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
                }
            }
        }
    }
}

void flash_attention_kv_quant_strided_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V, const Tensor* attn_bias,
    const Tensor* past_k_i8, const Tensor* past_v_i8,
    const Tensor* past_ks, const Tensor* past_vs,
    Tensor* Y, Tensor* pres_k_i8, Tensor* pres_v_i8,
    Tensor* pres_ks, Tensor* pres_vs,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap, int kv_seq_stride
) {
    if (!Q || !K || !V || !Y || !pres_k_i8 || !pres_v_i8 || !pres_ks || !pres_vs) return;
    if (!Q->data || !K->data || !V->data || !Y->data || !pres_k_i8->data || !pres_v_i8->data || !pres_ks->data || !pres_vs->data) return;
    int rank = Q->ndim;
    int B = Q->shape[0];
    int qh = (rank == 4) ? Q->shape[1] : q_num_heads;
    int kvh = (rank == 4) ? K->shape[1] : kv_num_heads;
    if (B <= 0 || qh <= 0 || kvh <= 0 || (qh % kvh) != 0) return;
    int cur_seq = (rank == 4) ? K->shape[2] : K->shape[1];
    int hd = (rank == 4) ? Q->shape[3] : (Q->shape[2] / qh);
    int vd = (rank == 4) ? V->shape[3] : (V->shape[2] / kvh);
    int past_seq = (past_k_i8 && past_k_i8->data && past_k_i8->ndim == 4) ? past_k_i8->shape[2] : 0;
    int tot_seq = past_seq + cur_seq;
    int seq_stride = (kv_seq_stride >= tot_seq) ? kv_seq_stride : tot_seq;
    int past_stride = (kv_seq_stride >= past_seq && kv_seq_stride > 0) ? kv_seq_stride : past_seq;
    tkv_quant_append_i8_strided(past_k_i8, past_ks, K, pres_k_i8, pres_ks, rank, B, kvh, past_seq, cur_seq, hd, seq_stride, past_stride);
    tkv_quant_append_i8_strided(past_v_i8, past_vs, V, pres_v_i8, pres_vs, rank, B, kvh, past_seq, cur_seq, vd, seq_stride, past_stride);
    if (tot_seq <= 0) { memset(Y->data, 0, Y->size * get_dtype_size(Y->dtype)); return; }

    Tensor k_sc_view = *pres_ks;
    Tensor v_sc_view = *pres_vs;
    int sc_shp[3] = {B, kvh, seq_stride};
    k_sc_view.ndim = 3; k_sc_view.shape = sc_shp; k_sc_view.size = (size_t)B * (size_t)kvh * (size_t)seq_stride;
    v_sc_view.ndim = 3; v_sc_view.shape = sc_shp; v_sc_view.size = k_sc_view.size;
    quantized_kv_attention_strided_forward(Q, pres_k_i8, pres_v_i8, &k_sc_view, &v_sc_view, attn_bias, Y, qh, kvh, scale, is_causal, window_size, softcap, seq_stride);
}

void flash_attention_kv_quant_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V, const Tensor* attn_bias,
    const Tensor* past_k_i8, const Tensor* past_v_i8,
    const Tensor* past_ks, const Tensor* past_vs,
    Tensor* Y, Tensor* pres_k_i8, Tensor* pres_v_i8,
    Tensor* pres_ks, Tensor* pres_vs,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap
) {
    flash_attention_kv_quant_strided_forward(
        Q, K, V, attn_bias, past_k_i8, past_v_i8, past_ks, past_vs,
        Y, pres_k_i8, pres_v_i8, pres_ks, pres_vs,
        q_num_heads, kv_num_heads, scale, is_causal, window_size, softcap, 0
    );
}
