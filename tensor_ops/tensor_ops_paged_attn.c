#include "tensor_ops_internal.h"
#include "internal/fast_math.h"

static inline size_t paged_q_offset(int rank, int b, int qh, int sq, int Q_H, int S_q, int D) {
    if (rank == 4) {
        return (((size_t)b * (size_t)Q_H + (size_t)qh) * (size_t)S_q + (size_t)sq) * (size_t)D;
    }
    return (((size_t)b * (size_t)S_q + (size_t)sq) * (size_t)Q_H + (size_t)qh) * (size_t)D;
}

void paged_attention_forward(const Tensor* Q, const Tensor* key_cache,
                             const Tensor* value_cache, const Tensor* block_tables,
                             const Tensor* context_lens, const Tensor* alibi_slopes,
                             Tensor* Y, int q_num_heads, int kv_num_heads,
                             float scale, int is_causal, float softcap) {
    if (!Q || !key_cache || !value_cache || !block_tables || !context_lens || !Y) return;
    if (!Q->data || !key_cache->data || !value_cache->data || !block_tables->data || !context_lens->data || !Y->data) return;
    if ((Q->ndim != 3 && Q->ndim != 4) || key_cache->ndim != 4 || value_cache->ndim != 4) return;
    if (block_tables->ndim != 2 || context_lens->ndim != 1) return;

    int rank = Q->ndim;
    int B = Q->shape[0];
    int Q_H = (rank == 4) ? Q->shape[1] : q_num_heads;
    int S_q = (rank == 4) ? Q->shape[2] : Q->shape[1];
    if (B <= 0 || Q_H <= 0 || S_q <= 0) return;
    int D_h = (rank == 4) ? Q->shape[3] : (Q->shape[2] / Q_H);

    int num_blocks = key_cache->shape[0];
    int KV_H = key_cache->shape[1];
    int block_size = key_cache->shape[2];
    int D_v = value_cache->shape[3];
    if (kv_num_heads > 0 && KV_H != kv_num_heads) return;
    if (KV_H <= 0 || Q_H % KV_H != 0 || block_size <= 0 || D_h <= 0 || D_v <= 0) return;
    if (key_cache->shape[3] != D_h || value_cache->shape[0] != num_blocks ||
        value_cache->shape[1] != KV_H || value_cache->shape[2] != block_size) return;
    if (block_tables->shape[0] != B || context_lens->shape[0] != B) return;

    int max_blocks_per_seq = block_tables->shape[1];
    int group_rep = Q_H / KV_H;
    float eff_scale = (scale == 0.0f) ? (1.0f / sqrtf((float)D_h)) : scale;
    int has_alibi = (alibi_slopes != NULL && alibi_slopes->data != NULL && alibi_slopes->size >= (size_t)Q_H);
    int fast_f32 = (Q->dtype == DTYPE_FLOAT32 && key_cache->dtype == DTYPE_FLOAT32 &&
                    value_cache->dtype == DTYPE_FLOAT32 && Y->dtype == DTYPE_FLOAT32);

    size_t tasks = (size_t)B * (size_t)Q_H * (size_t)S_q;
    #pragma omp parallel for collapse(3) if(tasks >= 8)
    for (int b = 0; b < B; ++b) {
        for (int qh = 0; qh < Q_H; ++qh) {
            for (int sq = 0; sq < S_q; ++sq) {
                int kvh = qh / group_rep;
                int ctx_len = (int)get_value_as_int64(context_lens, (size_t)b);
                size_t q_off = paged_q_offset(rank, b, qh, sq, Q_H, S_q, D_h);
                size_t y_off = paged_q_offset(rank, b, qh, sq, Q_H, S_q, D_v);

                if (ctx_len <= 0) {
                    for (int dv = 0; dv < D_v; ++dv) set_tensor_value_from_float(Y, y_off + (size_t)dv, 0.0);
                    continue;
                }

                int q_abs_pos = (ctx_len >= S_q) ? (ctx_len - S_q + sq) : sq;
                int eff_kv_limit = is_causal ? (q_abs_pos + 1) : ctx_len;
                if (eff_kv_limit > ctx_len) eff_kv_limit = ctx_len;
                if (eff_kv_limit <= 0) {
                    for (int dv = 0; dv < D_v; ++dv) set_tensor_value_from_float(Y, y_off + (size_t)dv, 0.0);
                    continue;
                }

                double slope = has_alibi ? get_value_as_double(alibi_slopes, (size_t)qh) : 0.0;
                double stack_acc[256];
                double* o_acc = (D_v <= 256) ? stack_acc : (double*)malloc((size_t)D_v * sizeof(double));
                if (!o_acc) continue;
                for (int dv = 0; dv < D_v; ++dv) o_acc[dv] = 0.0;

                double m_i = -INFINITY;
                double l_i = 0.0;
                int active_blocks = (eff_kv_limit + block_size - 1) / block_size;
                if (active_blocks > max_blocks_per_seq) active_blocks = max_blocks_per_seq;

                for (int lb = 0; lb < active_blocks; ++lb) {
                    int phys_blk = (int)get_value_as_int64(block_tables, (size_t)b * (size_t)max_blocks_per_seq + (size_t)lb);
                    if (phys_blk < 0 || phys_blk >= num_blocks) continue;
                    int tok_start = lb * block_size;
                    int tok_cnt = eff_kv_limit - tok_start;
                    if (tok_cnt > block_size) tok_cnt = block_size;

                    size_t k_blk_base = (((size_t)phys_blk * (size_t)KV_H + (size_t)kvh) * (size_t)block_size) * (size_t)D_h;
                    size_t v_blk_base = (((size_t)phys_blk * (size_t)KV_H + (size_t)kvh) * (size_t)block_size) * (size_t)D_v;

                    for (int bo = 0; bo < tok_cnt; ++bo) {
                        int kv_pos = tok_start + bo;
                        double dot = 0.0;
                        if (fast_f32) {
                            const float* qp = ((const float*)Q->data) + q_off;
                            const float* kp = ((const float*)key_cache->data) + k_blk_base + (size_t)bo * (size_t)D_h;
                            float df = 0.0f;
                            for (int d = 0; d < D_h; ++d) df += qp[d] * kp[d];
                            dot = (double)df;
                        } else {
                            size_t ko = k_blk_base + (size_t)bo * (size_t)D_h;
                            for (int d = 0; d < D_h; ++d) {
                                dot += get_value_as_double(Q, q_off + (size_t)d) * get_value_as_double(key_cache, ko + (size_t)d);
                            }
                        }

                        double sc = dot * (double)eff_scale;
                        if (softcap > 0.0f) {
                            sc = (double)softcap * tanh(sc / (double)softcap);
                        }
                        if (has_alibi) {
                            sc += slope * (double)(kv_pos - q_abs_pos);
                        }

                        double m_new = (sc > m_i) ? sc : m_i;
                        double alpha = isfinite(m_i) ? exp(m_i - m_new) : 0.0;
                        double p = exp(sc - m_new);
                        l_i = l_i * alpha + p;
                        m_i = m_new;

                        size_t vo = v_blk_base + (size_t)bo * (size_t)D_v;
                        if (fast_f32) {
                            const float* vp = ((const float*)value_cache->data) + vo;
                            for (int dv = 0; dv < D_v; ++dv) {
                                o_acc[dv] = o_acc[dv] * alpha + p * (double)vp[dv];
                            }
                        } else {
                            for (int dv = 0; dv < D_v; ++dv) {
                                o_acc[dv] = o_acc[dv] * alpha + p * get_value_as_double(value_cache, vo + (size_t)dv);
                            }
                        }
                    }
                }

                double inv_l = (l_i > 0.0) ? (1.0 / l_i) : 0.0;
                if (fast_f32) {
                    float* yp = ((float*)Y->data) + y_off;
                    for (int dv = 0; dv < D_v; ++dv) yp[dv] = (float)(o_acc[dv] * inv_l);
                } else {
                    for (int dv = 0; dv < D_v; ++dv) {
                        set_tensor_value_from_float(Y, y_off + (size_t)dv, o_acc[dv] * inv_l);
                    }
                }
                if (o_acc != stack_acc) free(o_acc);
            }
        }
    }
}

static inline size_t qkv_out_offset(int out_ndim, int b, int h, int s, int H, int S, int D) {
    if (out_ndim == 4) {
        return (((size_t)b * (size_t)H + (size_t)h) * (size_t)S + (size_t)s) * (size_t)D;
    }
    return (((size_t)b * (size_t)S + (size_t)s) * (size_t)H + (size_t)h) * (size_t)D;
}

static inline int resolve_qkv_rope_cache_base(
    const Tensor* cos_cache, const Tensor* pos_ids, int B, int S, int b, int s, int rot_half, size_t* out_base
) {
    int64_t pos = s;
    if (pos_ids && pos_ids->data && pos_ids->size > 0) {
        size_t pidx = 0;
        if (pos_ids->size == 1) pidx = 0;
        else if (pos_ids->ndim == 1) pidx = (size_t)s;
        else if (pos_ids->ndim == 2) {
            int pb = (pos_ids->shape[0] == 1) ? 0 : b;
            int ps = (pos_ids->shape[1] == 1) ? 0 : s;
            pidx = (size_t)pb * (size_t)pos_ids->shape[1] + (size_t)ps;
        } else {
            pidx = (size_t)b * (size_t)S + (size_t)s;
        }
        if (pidx >= pos_ids->size) return 0;
        pos = get_value_as_int64(pos_ids, pidx);
        if (pos < 0) return 0;
    }
    (void)B;
    size_t c_base = 0;
    if (cos_cache->ndim == 3 && (!pos_ids || !pos_ids->data || pos_ids->size == 0)) {
        int cb = (cos_cache->shape[0] == 1) ? 0 : b;
        if (pos >= cos_cache->shape[1]) return 0;
        c_base = ((size_t)cb * (size_t)cos_cache->shape[1] + (size_t)pos) * (size_t)rot_half;
    } else {
        if (pos >= cos_cache->shape[0]) return 0;
        c_base = (size_t)pos * (size_t)rot_half;
    }
    *out_base = c_base;
    return 1;
}

void qkv_rope_split_forward(const Tensor* qkv, const Tensor* cos_cache,
                            const Tensor* sin_cache, const Tensor* position_ids,
                            Tensor* Q_out, Tensor* K_out, Tensor* V_out,
                            int q_num_heads, int kv_num_heads,
                            int rotary_dim, int interleaved) {
    if (!qkv || !cos_cache || !sin_cache || !Q_out || !K_out || !V_out) return;
    if (!qkv->data || !cos_cache->data || !sin_cache->data || !Q_out->data || !K_out->data || !V_out->data) return;
    if (qkv->ndim != 3 || q_num_heads <= 0 || kv_num_heads <= 0) return;

    int B = qkv->shape[0];
    int S = qkv->shape[1];
    int total_cols = qkv->shape[2];
    int total_heads = q_num_heads + 2 * kv_num_heads;
    if (B <= 0 || S <= 0 || total_cols <= 0 || total_cols % total_heads != 0) return;

    int D = total_cols / total_heads;
    int rdim = (rotary_dim > 0) ? rotary_dim : D;
    if (rdim <= 0 || rdim > D || (rdim & 1) != 0) return;
    int rhalf = rdim / 2;
    if (cos_cache->ndim < 2 || sin_cache->ndim != cos_cache->ndim) return;
    if (cos_cache->shape[cos_cache->ndim - 1] < rhalf || sin_cache->shape[sin_cache->ndim - 1] < rhalf) return;

    int q_cols = q_num_heads * D;
    int kv_cols = kv_num_heads * D;

    #pragma omp parallel for collapse(2) if((size_t)B * (size_t)S * (size_t)total_cols >= 8192)
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < S; ++s) {
            size_t c_base = 0;
            if (!resolve_qkv_rope_cache_base(cos_cache, position_ids, B, S, b, s, rhalf, &c_base)) continue;
            size_t in_row = ((size_t)b * (size_t)S + (size_t)s) * (size_t)total_cols;

            for (int h = 0; h < q_num_heads; ++h) {
                size_t src = in_row + (size_t)h * (size_t)D;
                size_t dst = qkv_out_offset(Q_out->ndim, b, h, s, q_num_heads, S, D);
                for (int i = 0; i < rhalf; ++i) {
                    double cv = get_value_as_double(cos_cache, c_base + (size_t)i);
                    double sv = get_value_as_double(sin_cache, c_base + (size_t)i);
                    size_t i0 = interleaved ? (size_t)(2 * i) : (size_t)i;
                    size_t i1 = interleaved ? (size_t)(2 * i + 1) : (size_t)(i + rhalf);
                    double x0 = get_value_as_double(qkv, src + i0);
                    double x1 = get_value_as_double(qkv, src + i1);
                    set_tensor_value_from_float(Q_out, dst + i0, x0 * cv - x1 * sv);
                    set_tensor_value_from_float(Q_out, dst + i1, x0 * sv + x1 * cv);
                }
                for (int d = rdim; d < D; ++d) {
                    set_tensor_value_from_float(Q_out, dst + (size_t)d, get_value_as_double(qkv, src + (size_t)d));
                }
            }

            for (int h = 0; h < kv_num_heads; ++h) {
                size_t k_src = in_row + (size_t)q_cols + (size_t)h * (size_t)D;
                size_t v_src = in_row + (size_t)(q_cols + kv_cols) + (size_t)h * (size_t)D;
                size_t k_dst = qkv_out_offset(K_out->ndim, b, h, s, kv_num_heads, S, D);
                size_t v_dst = qkv_out_offset(V_out->ndim, b, h, s, kv_num_heads, S, D);
                for (int i = 0; i < rhalf; ++i) {
                    double cv = get_value_as_double(cos_cache, c_base + (size_t)i);
                    double sv = get_value_as_double(sin_cache, c_base + (size_t)i);
                    size_t i0 = interleaved ? (size_t)(2 * i) : (size_t)i;
                    size_t i1 = interleaved ? (size_t)(2 * i + 1) : (size_t)(i + rhalf);
                    double x0 = get_value_as_double(qkv, k_src + i0);
                    double x1 = get_value_as_double(qkv, k_src + i1);
                    set_tensor_value_from_float(K_out, k_dst + i0, x0 * cv - x1 * sv);
                    set_tensor_value_from_float(K_out, k_dst + i1, x0 * sv + x1 * cv);
                }
                for (int d = rdim; d < D; ++d) {
                    set_tensor_value_from_float(K_out, k_dst + (size_t)d, get_value_as_double(qkv, k_src + (size_t)d));
                }
                for (int d = 0; d < D; ++d) {
                    set_tensor_value_from_float(V_out, v_dst + (size_t)d, get_value_as_double(qkv, v_src + (size_t)d));
                }
            }
        }
    }
}
