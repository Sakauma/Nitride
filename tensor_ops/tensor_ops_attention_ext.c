#include "internal/attention_ext.h"

static int attn_tensor_all_finite_f32(const Tensor* t) {
    if (!t || !t->data) return 1;
    if (t->dtype != DTYPE_FLOAT32) return 0;
    const float* p = (const float*)t->data;
    for (size_t i = 0; i < t->size; ++i) {
        if (!isfinite(p[i])) return 0;
    }
    return 1;
}

static void attn_populate_present_cache(
    const Tensor* past_t, const Tensor* cur_t, Tensor* present_t,
    int input_rank, int batch_size, int kv_heads, int past_seq, int cur_seq, int dim_size
) {
    if (!present_t || !present_t->data || present_t->size == 0) return;
    int total_seq = past_seq + cur_seq;
    size_t elem_bytes = get_dtype_size(present_t->dtype);
    int same_past_dt = (past_t && past_t->dtype == present_t->dtype);
    int same_cur_dt = (cur_t && cur_t->dtype == present_t->dtype);

    #pragma omp parallel for collapse(2) if((size_t)batch_size * (size_t)kv_heads * (size_t)total_seq * (size_t)dim_size >= TENSOR_OMP_THRESHOLD * 4)
    for (int b = 0; b < batch_size; ++b) {
        for (int kh = 0; kh < kv_heads; ++kh) {
            size_t dst_head = ((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)total_seq * (size_t)dim_size;
            if (past_seq > 0 && past_t && past_t->data) {
                size_t src_past = ((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)past_seq * (size_t)dim_size;
                size_t count = (size_t)past_seq * (size_t)dim_size;
                if (same_past_dt && elem_bytes > 0) {
                    memcpy((uint8_t*)present_t->data + dst_head * elem_bytes,
                           (const uint8_t*)past_t->data + src_past * elem_bytes,
                           count * elem_bytes);
                } else {
                    for (size_t i = 0; i < count; ++i) copy_tensor_element(present_t, dst_head + i, past_t, src_past + i);
                }
            }
            if (cur_seq > 0 && cur_t && cur_t->data) {
                size_t dst_cur = dst_head + (size_t)past_seq * (size_t)dim_size;
                if (input_rank == 4 && same_cur_dt && elem_bytes > 0) {
                    size_t src_cur = ((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)cur_seq * (size_t)dim_size;
                    memcpy((uint8_t*)present_t->data + dst_cur * elem_bytes,
                           (const uint8_t*)cur_t->data + src_cur * elem_bytes,
                           (size_t)cur_seq * (size_t)dim_size * elem_bytes);
                } else {
                    for (int s = 0; s < cur_seq; ++s) {
                        size_t src_off = attn_kv_src_offset(input_rank, b, kh, s, kv_heads, cur_seq, dim_size);
                        size_t dst_off = dst_cur + (size_t)s * (size_t)dim_size;
                        if (same_cur_dt && elem_bytes > 0) {
                            memcpy((uint8_t*)present_t->data + dst_off * elem_bytes,
                                   (const uint8_t*)cur_t->data + src_off * elem_bytes,
                                   (size_t)dim_size * elem_bytes);
                        } else {
                            for (int d = 0; d < dim_size; ++d) copy_tensor_element(present_t, dst_off + (size_t)d, cur_t, src_off + (size_t)d);
                        }
                    }
                }
            }
        }
    }
}

TENSOR_TARGET_CLONES
static void attention_ext_compute(
    const Tensor* Q, const Tensor* K, const Tensor* V,
    const Tensor* attn_mask, const Tensor* past_key,
    const Tensor* past_value, const Tensor* nonpad_kv_seqlen,
    Tensor* Y, Tensor* present_key, Tensor* present_value,
    Tensor* qk_output, int input_rank, int batch_size,
    int q_heads, int kv_heads, int q_seq, int past_seq, int kv_seq,
    int head_size, int v_head_size, double score_scale, int is_causal,
    double cap, int softmax_precision, int qk_matmul_output_mode,
    int left_window_size, int right_window_size
) {
    int total_seq = past_seq + kv_seq;
    int head_repeat = q_heads / kv_heads;
    int has_nonpad = (nonpad_kv_seqlen && nonpad_kv_seqlen->data && nonpad_kv_seqlen->size >= (size_t)batch_size) ? 1 : 0;
    const Tensor* eff_k = (present_key && present_key->data) ? present_key : NULL;
    const Tensor* eff_v = (present_value && present_value->data) ? present_value : NULL;
    int need_raw_qk = (qk_output && qk_output->data && qk_matmul_output_mode != 3) ? 1 : 0;
    int need_sm_qk = (qk_output && qk_output->data && qk_matmul_output_mode == 3) ? 1 : 0;
    int fast_f32_finite = (
        !need_raw_qk
        && Q->dtype == DTYPE_FLOAT32
        && K->dtype == DTYPE_FLOAT32
        && V->dtype == DTYPE_FLOAT32
        && Y->dtype == DTYPE_FLOAT32
        && (!past_key || past_key->dtype == DTYPE_FLOAT32)
        && (!past_value || past_value->dtype == DTYPE_FLOAT32)
        && (softmax_precision < 0 || softmax_precision == (int)DTYPE_FLOAT32)
        && attn_tensor_all_finite_f32(Q)
        && (eff_k ? attn_tensor_all_finite_f32(eff_k) : (attn_tensor_all_finite_f32(past_key) && attn_tensor_all_finite_f32(K)))
        && (!attn_mask || !attn_mask->data || attn_mask->dtype == DTYPE_BOOL || attn_tensor_all_finite_f32(attn_mask))
    );
    size_t total_rows = (size_t)batch_size * (size_t)q_heads * (size_t)q_seq;

    #pragma omp parallel for collapse(3) if(total_rows * (size_t)total_seq * (size_t)head_size >= 131072)
    for (int batch = 0; batch < batch_size; ++batch) {
        for (int q_head = 0; q_head < q_heads; ++q_head) {
            for (int query = 0; query < q_seq; ++query) {
                double stack_scores[256];
                double stack_acc[256];
                double* scores = (total_seq <= 256) ? stack_scores : (double*)malloc((size_t)total_seq * sizeof(double));
                double* y_acc = (v_head_size <= 256) ? stack_acc : (double*)malloc((size_t)v_head_size * sizeof(double));
                if (!scores || !y_acc) {
                    if (scores && scores != stack_scores) free(scores);
                    if (y_acc && y_acc != stack_acc) free(y_acc);
                    continue;
                }

                int kv_head = q_head / head_repeat;
                int64_t nonpad_b = has_nonpad ? get_value_as_int64(nonpad_kv_seqlen, (size_t)batch) : 0;
                int64_t offset_b = (past_seq == 0 && has_nonpad) ? (nonpad_b - (int64_t)q_seq) : (int64_t)past_seq;

                size_t q_base = (input_rank == 4)
                    ? ((((size_t)batch * (size_t)q_heads + (size_t)q_head) * (size_t)q_seq + (size_t)query) * (size_t)head_size)
                    : ((((size_t)batch * (size_t)q_seq + (size_t)query) * (size_t)q_heads + (size_t)q_head) * (size_t)head_size);
                size_t y_base = (input_rank == 4)
                    ? ((((size_t)batch * (size_t)q_heads + (size_t)q_head) * (size_t)q_seq + (size_t)query) * (size_t)v_head_size)
                    : ((((size_t)batch * (size_t)q_seq + (size_t)query) * (size_t)q_heads + (size_t)q_head) * (size_t)v_head_size);
                size_t qk_base = (((size_t)batch * (size_t)q_heads + (size_t)q_head) * (size_t)q_seq + (size_t)query) * (size_t)total_seq;

                int win_start = 0;
                int win_end = total_seq - 1;
                if (fast_f32_finite) {
                    int64_t pos = (int64_t)query + offset_b;
                    if (left_window_size >= 0 && pos - (int64_t)left_window_size > (int64_t)win_start) {
                        int64_t s = pos - (int64_t)left_window_size;
                        win_start = (s > (int64_t)total_seq) ? total_seq : (int)s;
                    }
                    if (is_causal && pos < (int64_t)win_end) {
                        win_end = (pos < -1) ? -1 : (int)pos;
                    }
                    if (right_window_size >= 0 && pos + (int64_t)right_window_size < (int64_t)win_end) {
                        int64_t e = pos + (int64_t)right_window_size;
                        win_end = (e < -1) ? -1 : (int)e;
                    }
                    if (has_nonpad && nonpad_b - 1 < (int64_t)win_end) {
                        win_end = (nonpad_b - 1 < -1) ? -1 : (int)(nonpad_b - 1);
                    }
                    if (need_sm_qk) {
                        for (int k0 = 0; k0 < win_start && k0 < total_seq; ++k0) ((float*)qk_output->data)[qk_base + (size_t)k0] = 0.0f;
                        for (int k1 = (win_end + 1 > 0 ? win_end + 1 : 0); k1 < total_seq; ++k1) ((float*)qk_output->data)[qk_base + (size_t)k1] = 0.0f;
                    }
                }

                int all_bias_neginf = 1, has_nan = 0;
                double max_score = -INFINITY;

                for (int key = win_start; key <= win_end; ++key) {
                    double bias = attn_ext_mask_value(attn_mask, batch, q_head, query, key, total_seq);
                    if (!fast_f32_finite) {
                        if (is_causal && (int64_t)key > (int64_t)query + offset_b) bias += -INFINITY;
                        if (left_window_size >= 0 || right_window_size >= 0) {
                            int64_t diff = ((int64_t)query + offset_b) - (int64_t)key;
                            if ((left_window_size >= 0 && diff > (int64_t)left_window_size) ||
                                (right_window_size >= 0 && (-diff) > (int64_t)right_window_size)) {
                                bias += -INFINITY;
                            }
                        }
                        if (has_nonpad && (int64_t)key >= nonpad_b) bias += -INFINITY;
                    }
                    if (!(isinf(bias) && bias < 0.0)) all_bias_neginf = 0;
                    else if (fast_f32_finite) {
                        scores[key] = -INFINITY;
                        continue;
                    }

                    const Tensor* k_src = eff_k ? eff_k : ((key < past_seq) ? past_key : K);
                    size_t k_base = eff_k
                        ? ((((size_t)batch * (size_t)kv_heads + (size_t)kv_head) * (size_t)total_seq + (size_t)key) * (size_t)head_size)
                        : ((key < past_seq)
                            ? ((((size_t)batch * (size_t)kv_heads + (size_t)kv_head) * (size_t)past_seq + (size_t)key) * (size_t)head_size)
                            : attn_kv_src_offset(input_rank, batch, kv_head, key - past_seq, kv_heads, kv_seq, head_size));

                    double dot = 0.0;
                    if (Q->dtype == DTYPE_FLOAT32 && k_src->dtype == DTYPE_FLOAT32) {
                        const float* __restrict qp = (const float*)Q->data + q_base;
                        const float* __restrict kp = (const float*)k_src->data + k_base;
                        float dot_f = 0.0f;
                        for (int d = 0; d < head_size; ++d) dot_f += qp[d] * kp[d];
                        dot = (double)dot_f;
                    } else {
                        for (int d = 0; d < head_size; ++d) dot += get_value_as_double(Q, q_base + (size_t)d) * get_value_as_double(k_src, k_base + (size_t)d);
                    }
                    double raw_s = dot * score_scale;
                    double capped_s = (cap > 0.0) ? (fast_f32_finite ? ((double)fast_tanhf_finite((float)(raw_s / cap)) * cap) : (tanh(raw_s / cap) * cap)) : raw_s;
                    double with_bias = capped_s + bias;

                    if (need_raw_qk) {
                        set_tensor_value_from_float(qk_output, qk_base + (size_t)key, (qk_matmul_output_mode == 2) ? with_bias : capped_s);
                    }

                    double sm_in = attn_round_to_dtype(with_bias, softmax_precision);
                    scores[key] = sm_in;
                    if (isnan(sm_in)) has_nan = 1;
                    else if (sm_in > max_score) max_score = sm_in;
                }

                if (win_start > win_end || all_bias_neginf || (!has_nan && isinf(max_score) && max_score < 0.0)) {
                    if (need_sm_qk) {
                        for (int key = 0; key < total_seq; ++key) set_tensor_value_from_float(qk_output, qk_base + (size_t)key, 0.0);
                    }
                    for (int vd = 0; vd < v_head_size; ++vd) set_tensor_value_from_float(Y, y_base + (size_t)vd, 0.0);
                    if (scores != stack_scores) free(scores);
                    if (y_acc != stack_acc) free(y_acc);
                    continue;
                }

                if (has_nan) {
                    if (need_sm_qk) {
                        for (int key = 0; key < total_seq; ++key) set_tensor_value_from_float(qk_output, qk_base + (size_t)key, NAN);
                    }
                    for (int vd = 0; vd < v_head_size; ++vd) set_tensor_value_from_float(Y, y_base + (size_t)vd, NAN);
                    if (scores != stack_scores) free(scores);
                    if (y_acc != stack_acc) free(y_acc);
                    continue;
                }

                double denom = 0.0;
                for (int key = win_start; key <= win_end; ++key) {
                    double w = (isinf(scores[key]) && scores[key] < 0.0)
                        ? 0.0
                        : (fast_f32_finite ? (double)fast_expf_neg_finite((float)(scores[key] - max_score)) : exp(scores[key] - max_score));
                    scores[key] = w;
                    denom += w;
                }
                double inv_denom = (denom > 0.0) ? (1.0 / denom) : 0.0;
                for (int key = win_start; key <= win_end; ++key) {
                    double p = fast_f32_finite ? (double)(float)(scores[key] * inv_denom) : attn_round_to_dtype(scores[key] * inv_denom, softmax_precision);
                    if (need_sm_qk) {
                        set_tensor_value_from_float(qk_output, qk_base + (size_t)key, p);
                    }
                    scores[key] = fast_f32_finite ? p : attn_round_to_dtype(p, (int)Q->dtype);
                }

                for (int vd = 0; vd < v_head_size; ++vd) y_acc[vd] = 0.0;
                for (int key = win_start; key <= win_end; ++key) {
                    double w = scores[key];
                    if (w == 0.0) continue;
                    const Tensor* v_src = eff_v ? eff_v : ((key < past_seq) ? past_value : V);
                    size_t v_row = eff_v
                        ? ((((size_t)batch * (size_t)kv_heads + (size_t)kv_head) * (size_t)total_seq + (size_t)key) * (size_t)v_head_size)
                        : ((key < past_seq)
                            ? ((((size_t)batch * (size_t)kv_heads + (size_t)kv_head) * (size_t)past_seq + (size_t)key) * (size_t)v_head_size)
                            : attn_kv_src_offset(input_rank, batch, kv_head, key - past_seq, kv_heads, kv_seq, v_head_size));
                    if (v_src->dtype == DTYPE_FLOAT32) {
                        const float* __restrict vp = (const float*)v_src->data + v_row;
                        for (int vd = 0; vd < v_head_size; ++vd) y_acc[vd] += w * (double)vp[vd];
                    } else {
                        for (int vd = 0; vd < v_head_size; ++vd) y_acc[vd] += w * get_value_as_double(v_src, v_row + (size_t)vd);
                    }
                }
                if (Y->dtype == DTYPE_FLOAT32) {
                    float* __restrict yp = (float*)Y->data + y_base;
                    for (int vd = 0; vd < v_head_size; ++vd) yp[vd] = (float)y_acc[vd];
                } else {
                    for (int vd = 0; vd < v_head_size; ++vd) set_tensor_value_from_float(Y, y_base + (size_t)vd, y_acc[vd]);
                }

                if (scores != stack_scores) free(scores);
                if (y_acc != stack_acc) free(y_acc);
            }
        }
    }
}

void attention_ext_forward(const Tensor* Q, const Tensor* K, const Tensor* V,
                           const Tensor* attn_mask, const Tensor* past_key,
                           const Tensor* past_value, const Tensor* nonpad_kv_seqlen,
                           Tensor* Y, Tensor* present_key, Tensor* present_value,
                           Tensor* qk_output, int q_num_heads, int kv_num_heads,
                           float scale, int is_causal, float softcap,
                           int softmax_precision, int qk_matmul_output_mode,
                           int left_window_size, int right_window_size) {
    if (!Q || !K || !V || !Y || !Q->data || !K->data || !V->data || !Y->data) return;
    int input_rank = Q->ndim;
    if ((input_rank != 3 && input_rank != 4) || K->ndim != input_rank || V->ndim != input_rank || Y->ndim != input_rank) return;

    int batch_size = Q->shape[0];
    int q_heads = (input_rank == 4) ? Q->shape[1] : q_num_heads;
    int kv_heads = (input_rank == 4) ? K->shape[1] : kv_num_heads;
    if (q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0) return;

    int q_seq = (input_rank == 4) ? Q->shape[2] : Q->shape[1];
    int kv_seq = (input_rank == 4) ? K->shape[2] : K->shape[1];
    int head_size = (input_rank == 4) ? Q->shape[3] : (Q->shape[2] / q_heads);
    int v_head_size = (input_rank == 4) ? V->shape[3] : (V->shape[2] / kv_heads);
    int past_seq = (past_key && past_key->data && past_key->ndim == 4) ? past_key->shape[2] : 0;

    attn_populate_present_cache(past_key, K, present_key, input_rank, batch_size, kv_heads, past_seq, kv_seq, head_size);
    attn_populate_present_cache(past_value, V, present_value, input_rank, batch_size, kv_heads, past_seq, kv_seq, v_head_size);

    if (batch_size <= 0 || q_seq <= 0 || head_size <= 0 || v_head_size <= 0) return;
    int total_seq = past_seq + kv_seq;
    if (total_seq <= 0) {
        for (size_t i = 0; i < Y->size; ++i) set_tensor_value_from_float(Y, i, 0.0);
        return;
    }

    double score_scale = scale >= 0.0f ? (double)scale : (1.0 / sqrt((double)head_size));
    double cap = softcap > 0.0f ? (double)softcap : 0.0;

    attention_ext_compute(
        Q, K, V, attn_mask, past_key, past_value, nonpad_kv_seqlen,
        Y, present_key, present_value, qk_output, input_rank, batch_size,
        q_heads, kv_heads, q_seq, past_seq, kv_seq, head_size, v_head_size,
        score_scale, is_causal, cap, softmax_precision, qk_matmul_output_mode,
        left_window_size, right_window_size
    );
}
