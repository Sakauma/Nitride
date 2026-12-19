#include "internal/fast_math.h"

#define FA_BR 16
#define FA_BC 32

static inline size_t fa_qo_offset(int rank, int b, int h, int s, int heads, int seq, int dim) {
    if (rank == 4) return (((size_t)b * (size_t)heads + (size_t)h) * (size_t)seq + (size_t)s) * (size_t)dim;
    return (((size_t)b * (size_t)seq + (size_t)s) * (size_t)heads + (size_t)h) * (size_t)dim;
}

static inline size_t fa_kv_cur_offset(int rank, int b, int kh, int s, int kv_heads, int cur_seq, int dim) {
    if (rank == 4) return (((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)cur_seq + (size_t)s) * (size_t)dim;
    return (((size_t)b * (size_t)cur_seq + (size_t)s) * (size_t)kv_heads + (size_t)kh) * (size_t)dim;
}

static void fa_write_present_kv_strided(
    const Tensor* past_t, const Tensor* cur_t, Tensor* pres_t,
    int rank, int B, int kv_heads, int past_seq, int cur_seq, int dim, int seq_stride, int past_stride
) {
    if (!pres_t || !pres_t->data || pres_t->size == 0) return;
    size_t eb = get_dtype_size(pres_t->dtype);
    int same_p = (past_t && past_t->dtype == pres_t->dtype);
    int same_c = (cur_t && cur_t->dtype == pres_t->dtype);
    int in_place = (past_t && past_t->data == pres_t->data && seq_stride == past_stride);

    #pragma omp parallel for collapse(2) if((size_t)B * (size_t)kv_heads * (size_t)(in_place ? cur_seq : (past_seq + cur_seq)) * (size_t)dim >= TENSOR_OMP_THRESHOLD * 2)
    for (int b = 0; b < B; ++b) {
        for (int kh = 0; kh < kv_heads; ++kh) {
            size_t dst_h = ((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)seq_stride * (size_t)dim;
            if (!in_place && past_seq > 0 && past_t && past_t->data) {
                size_t src_p = ((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)past_stride * (size_t)dim;
                size_t cnt = (size_t)past_seq * (size_t)dim;
                if (same_p && eb > 0) memcpy((uint8_t*)pres_t->data + dst_h * eb, (const uint8_t*)past_t->data + src_p * eb, cnt * eb);
                else for (size_t i = 0; i < cnt; ++i) copy_tensor_element(pres_t, dst_h + i, past_t, src_p + i);
            }
            if (cur_seq > 0 && cur_t && cur_t->data) {
                size_t dst_c = dst_h + (size_t)past_seq * (size_t)dim;
                for (int s = 0; s < cur_seq; ++s) {
                    size_t src_off = fa_kv_cur_offset(rank, b, kh, s, kv_heads, cur_seq, dim);
                    size_t dst_off = dst_c + (size_t)s * (size_t)dim;
                    if (same_c && eb > 0) memcpy((uint8_t*)pres_t->data + dst_off * eb, (const uint8_t*)cur_t->data + src_off * eb, (size_t)dim * eb);
                    else for (int d = 0; d < dim; ++d) copy_tensor_element(pres_t, dst_off + (size_t)d, cur_t, src_off + (size_t)d);
                }
            }
        }
    }
}

static inline double fa_read_bias(
    const Tensor* bias, int b, int qh, int q_idx, int k_idx,
    int B, int q_heads, int q_seq, int total_seq
) {
    (void)B; (void)q_heads; (void)q_seq; (void)total_seq;
    if (!bias || !bias->data || bias->size == 0) return 0.0;
    size_t idx = 0;
    if (bias->ndim == 2) {
        int r0 = (bias->shape[0] == 1) ? 0 : q_idx;
        int r1 = (bias->shape[1] == 1) ? 0 : k_idx;
        if (r0 >= bias->shape[0] || r1 >= bias->shape[1]) return 0.0;
        idx = (size_t)r0 * (size_t)bias->shape[1] + (size_t)r1;
    } else if (bias->ndim == 3) {
        int d0 = bias->shape[0];
        int c0 = (d0 == 1) ? 0 : ((d0 == q_heads) ? qh : b);
        int c1 = (bias->shape[1] == 1) ? 0 : q_idx;
        int c2 = (bias->shape[2] == 1) ? 0 : k_idx;
        idx = ((size_t)c0 * (size_t)bias->shape[1] + (size_t)c1) * (size_t)bias->shape[2] + (size_t)c2;
    } else if (bias->ndim >= 4) {
        int cb = (bias->shape[0] == 1) ? 0 : b;
        int ch = (bias->shape[1] == 1) ? 0 : qh;
        int cq = (bias->shape[2] == 1) ? 0 : q_idx;
        int ck = (bias->shape[3] == 1) ? 0 : k_idx;
        idx = (((size_t)cb * (size_t)bias->shape[1] + (size_t)ch) * (size_t)bias->shape[2] + (size_t)cq) * (size_t)bias->shape[3] + (size_t)ck;
    }
    if (idx >= bias->size) return 0.0;
    if (bias->dtype == DTYPE_BOOL) return get_value_as_int64(bias, idx) ? 0.0 : -INFINITY;
    return get_value_as_double(bias, idx);
}

TENSOR_TARGET_CLONES
static inline float fa_dot_f32(const float* __restrict qp, const float* __restrict kp, int dim) {
    float acc = 0.0f;
    for (int d = 0; d < dim; ++d) acc += qp[d] * kp[d];
    return acc;
}

TENSOR_TARGET_CLONES
static inline void fa_scale_acc_f32(float* __restrict op, float alpha, const float* __restrict vp, float p, int dv) {
    for (int d = 0; d < dv; ++d) op[d] = op[d] * alpha + p * vp[d];
}

TENSOR_TARGET_CLONES
static inline void fa_fma_v_f32(float* __restrict op, const float* __restrict vp, float p, int dv) {
    for (int d = 0; d < dv; ++d) op[d] += p * vp[d];
}

void flash_attention_strided_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V,
    const Tensor* attn_bias, const Tensor* past_key,
    const Tensor* past_value, Tensor* Y,
    Tensor* present_key, Tensor* present_value,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap, int kv_seq_stride
) {
    if (!Q || !K || !V || !Y || !Q->data || !K->data || !V->data || !Y->data) return;
    if ((Q->ndim != 3 && Q->ndim != 4) || K->ndim != Q->ndim || V->ndim != Q->ndim || Y->ndim != Q->ndim) return;

    int rank = Q->ndim;
    int B = Q->shape[0];
    int q_heads = (rank == 4) ? Q->shape[1] : q_num_heads;
    int kv_heads = (rank == 4) ? K->shape[1] : kv_num_heads;
    if (B <= 0 || q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0) return;

    int q_seq = (rank == 4) ? Q->shape[2] : Q->shape[1];
    int cur_seq = (rank == 4) ? K->shape[2] : K->shape[1];
    int head_dim = (rank == 4) ? Q->shape[3] : (Q->shape[2] / q_heads);
    int v_dim = (rank == 4) ? V->shape[3] : (V->shape[2] / kv_heads);
    if (q_seq <= 0 || cur_seq < 0 || head_dim <= 0 || v_dim <= 0) return;

    int past_seq = (past_key && past_key->data && past_key->ndim == 4) ? past_key->shape[2] : 0;
    int total_seq = past_seq + cur_seq;
    int seq_stride = (kv_seq_stride >= total_seq) ? kv_seq_stride : total_seq;
    int past_stride = (kv_seq_stride >= past_seq && kv_seq_stride > 0) ? kv_seq_stride : past_seq;
    fa_write_present_kv_strided(past_key, K, present_key, rank, B, kv_heads, past_seq, cur_seq, head_dim, seq_stride, past_stride);
    fa_write_present_kv_strided(past_value, V, present_value, rank, B, kv_heads, past_seq, cur_seq, v_dim, seq_stride, past_stride);
    if (total_seq <= 0) {
        memset(Y->data, 0, Y->size * get_dtype_size(Y->dtype));
        return;
    }

    const Tensor* eff_k = (present_key && present_key->data) ? present_key : NULL;
    const Tensor* eff_v = (present_value && present_value->data) ? present_value : NULL;
    double sc = (scale == 0.0f) ? (1.0 / sqrt((double)head_dim)) : (double)scale;
    int head_rep = q_heads / kv_heads;
    int all_f32 = (
        Q->dtype == DTYPE_FLOAT32 && K->dtype == DTYPE_FLOAT32 && V->dtype == DTYPE_FLOAT32 && Y->dtype == DTYPE_FLOAT32
        && (!past_key || past_key->dtype == DTYPE_FLOAT32) && (!past_value || past_value->dtype == DTYPE_FLOAT32)
        && (!eff_k || eff_k->dtype == DTYPE_FLOAT32) && (!eff_v || eff_v->dtype == DTYPE_FLOAT32)
    );
    int num_q_tiles = (q_seq + FA_BR - 1) / FA_BR;

    #pragma omp parallel for collapse(3) if((size_t)B * (size_t)q_heads * (size_t)q_seq * (size_t)total_seq * (size_t)head_dim >= 32768)
    for (int b = 0; b < B; ++b) {
        for (int qh = 0; qh < q_heads; ++qh) {
            for (int qt = 0; qt < num_q_tiles; ++qt) {
                int q_start = qt * FA_BR;
                int br = (q_start + FA_BR <= q_seq) ? FA_BR : (q_seq - q_start);
                int kh = qh / head_rep;

                float stack_o[FA_BR * 256];
                float* o_buf = (v_dim <= 256) ? stack_o : (float*)malloc((size_t)br * (size_t)v_dim * sizeof(float));
                if (!o_buf) continue;
                memset(o_buf, 0, (size_t)br * (size_t)v_dim * sizeof(float));

                float m_row[FA_BR], l_row[FA_BR];
                for (int r = 0; r < br; ++r) { m_row[r] = -INFINITY; l_row[r] = 0.0f; }

                int min_pos = past_seq + q_start;
                int max_pos = past_seq + q_start + br - 1;

                for (int k_blk = 0; k_blk < total_seq; k_blk += FA_BC) {
                    if (is_causal && k_blk > max_pos) break;
                    int k_end = (k_blk + FA_BC <= total_seq) ? (k_blk + FA_BC) : total_seq;
                    if (window_size >= 0 && (k_end - 1) < (min_pos - window_size)) continue;

                    for (int r = 0; r < br; ++r) {
                        int q_idx = q_start + r;
                        int pos = past_seq + q_idx;
                        int ks = (window_size >= 0 && (pos - window_size) > k_blk) ? (pos - window_size) : k_blk;
                        int ke = (is_causal && (pos + 1) < k_end) ? (pos + 1) : k_end;
                        if (ks >= ke) continue;

                        size_t q_off = fa_qo_offset(rank, b, qh, q_idx, q_heads, q_seq, head_dim);
                        float tile_s[FA_BC];
                        float m_tile = -INFINITY;

                        for (int k_idx = ks; k_idx < ke; ++k_idx) {
                            double dot = 0.0;
                            if (all_f32) {
                                const float* qp = (const float*)Q->data + q_off;
                                const float* kp = eff_k
                                    ? ((const float*)eff_k->data + (((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)seq_stride + (size_t)k_idx) * (size_t)head_dim)
                                    : ((k_idx < past_seq)
                                        ? ((const float*)past_key->data + (((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)past_stride + (size_t)k_idx) * (size_t)head_dim)
                                        : ((const float*)K->data + fa_kv_cur_offset(rank, b, kh, k_idx - past_seq, kv_heads, cur_seq, head_dim)));
                                dot = (double)fa_dot_f32(qp, kp, head_dim);
                            } else {
                                size_t k_off = eff_k
                                    ? ((((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)seq_stride + (size_t)k_idx) * (size_t)head_dim)
                                    : ((k_idx < past_seq)
                                        ? ((((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)past_stride + (size_t)k_idx) * (size_t)head_dim)
                                        : fa_kv_cur_offset(rank, b, kh, k_idx - past_seq, kv_heads, cur_seq, head_dim));
                                const Tensor* k_src = eff_k ? eff_k : ((k_idx < past_seq) ? past_key : K);
                                for (int d = 0; d < head_dim; ++d) dot += get_value_as_double(Q, q_off + (size_t)d) * get_value_as_double(k_src, k_off + (size_t)d);
                            }
                            double sv = dot * sc;
                            if (softcap > 0.0f) sv = (double)softcap * tanh(sv / (double)softcap);
                            if (attn_bias && attn_bias->data) sv += fa_read_bias(attn_bias, b, qh, q_idx, k_idx, B, q_heads, q_seq, total_seq);
                            float sf = (float)sv;
                            tile_s[k_idx - ks] = sf;
                            if (sf > m_tile) m_tile = sf;
                        }

                        if (!isfinite(m_tile) && m_tile < 0.0f) continue;
                        float m_old = m_row[r];
                        float m_new = (m_old > m_tile) ? m_old : m_tile;
                        float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                        float* orow = o_buf + (size_t)r * (size_t)v_dim;
                        float l_acc = l_row[r] * alpha;
                        int scaled_done = 0;

                        for (int k_idx = ks; k_idx < ke; ++k_idx) {
                            float sf = tile_s[k_idx - ks];
                            if (sf == -INFINITY) continue;
                            float p = expf(sf - m_new);
                            l_acc += p;
                            if (all_f32) {
                                const float* vp = eff_v
                                    ? ((const float*)eff_v->data + (((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)seq_stride + (size_t)k_idx) * (size_t)v_dim)
                                    : ((k_idx < past_seq)
                                        ? ((const float*)past_value->data + (((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)past_stride + (size_t)k_idx) * (size_t)v_dim)
                                        : ((const float*)V->data + fa_kv_cur_offset(rank, b, kh, k_idx - past_seq, kv_heads, cur_seq, v_dim)));
                                if (!scaled_done) { fa_scale_acc_f32(orow, alpha, vp, p, v_dim); scaled_done = 1; }
                                else fa_fma_v_f32(orow, vp, p, v_dim);
                            } else {
                                if (!scaled_done) { for (int d = 0; d < v_dim; ++d) orow[d] *= alpha; scaled_done = 1; }
                                size_t v_off = eff_v
                                    ? ((((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)seq_stride + (size_t)k_idx) * (size_t)v_dim)
                                    : ((k_idx < past_seq)
                                        ? ((((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)past_stride + (size_t)k_idx) * (size_t)v_dim)
                                        : fa_kv_cur_offset(rank, b, kh, k_idx - past_seq, kv_heads, cur_seq, v_dim));
                                const Tensor* v_src = eff_v ? eff_v : ((k_idx < past_seq) ? past_value : V);
                                for (int d = 0; d < v_dim; ++d) orow[d] += p * (float)get_value_as_double(v_src, v_off + (size_t)d);
                            }
                        }
                        if (!scaled_done && alpha != 1.0f) {
                            for (int d = 0; d < v_dim; ++d) orow[d] *= alpha;
                        }
                        m_row[r] = m_new;
                        l_row[r] = l_acc;
                    }
                }

                for (int r = 0; r < br; ++r) {
                    int q_idx = q_start + r;
                    size_t y_off = fa_qo_offset(rank, b, qh, q_idx, q_heads, q_seq, v_dim);
                    float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
                    const float* orow = o_buf + (size_t)r * (size_t)v_dim;
                    if (all_f32) {
                        float* yp = (float*)Y->data + y_off;
                        for (int d = 0; d < v_dim; ++d) yp[d] = orow[d] * inv_l;
                    } else {
                        for (int d = 0; d < v_dim; ++d) set_tensor_value_from_float(Y, y_off + (size_t)d, (double)(orow[d] * inv_l));
                    }
                }
                if (o_buf != stack_o) free(o_buf);
            }
        }
    }
}

void flash_attention_forward(const Tensor* Q, const Tensor* K, const Tensor* V,
                             const Tensor* attn_bias, const Tensor* past_key,
                             const Tensor* past_value, Tensor* Y,
                             Tensor* present_key, Tensor* present_value,
                             int q_num_heads, int kv_num_heads,
                             float scale, int is_causal, int window_size, float softcap) {
    flash_attention_strided_forward(
        Q, K, V, attn_bias, past_key, past_value, Y, present_key, present_value,
        q_num_heads, kv_num_heads, scale, is_causal, window_size, softcap, 0
    );
}
