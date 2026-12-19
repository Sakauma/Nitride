#include "tensor_ops_internal.h"

static int attention_mask_index(const Tensor* mask, int batch, int head, int query, int key, size_t* index) {
    if (!mask || !mask->data || !index || mask->ndim <= 0 || mask->ndim > 4) return 0;
    int target_coords[4] = {batch, head, query, key};
    int offset = 4 - mask->ndim;
    size_t flat = 0;
    size_t stride = 1;
    for (int dim = mask->ndim - 1; dim >= 0; --dim) {
        int coord = target_coords[dim + offset];
        int size = mask->shape[dim];
        if (size <= 0) {
            return 0;
        }
        if (size == 1) {
            coord = 0;
        } else if (coord < 0 || coord >= size) {
            return 0;
        }
        flat += (size_t)coord * stride;
        stride *= (size_t)size;
    }
    *index = flat;
    return 1;
}

static double attention_score_with_bias(const Tensor* Q, const Tensor* K, const Tensor* attn_mask,
                                        int batch, int q_head, int kv_head,
                                        int query, int key, int head_size,
                                        int q_seq, int kv_seq,
                                        double scale, int is_causal, double softcap) {
    size_t q_base = (((size_t)batch * (size_t)Q->shape[1] + (size_t)q_head) * (size_t)q_seq + (size_t)query)
                  * (size_t)head_size;
    size_t k_base = (((size_t)batch * (size_t)K->shape[1] + (size_t)kv_head) * (size_t)kv_seq + (size_t)key)
                  * (size_t)head_size;
    double score = 0.0;
    if (Q->dtype == DTYPE_FLOAT32 && K->dtype == DTYPE_FLOAT32) {
        const float* __restrict q_ptr = (const float*)Q->data + q_base;
        const float* __restrict k_ptr = (const float*)K->data + k_base;
        for (int dim = 0; dim < head_size; ++dim) {
            score += (double)q_ptr[dim] * (double)k_ptr[dim];
        }
    } else {
        for (int dim = 0; dim < head_size; ++dim) {
            score += get_value_as_double(Q, q_base + (size_t)dim) * get_value_as_double(K, k_base + (size_t)dim);
        }
    }
    score *= scale;

    if (softcap > 0.0) {
        score = tanh(score / softcap) * softcap;
    }

    if (attn_mask && attn_mask->data) {
        size_t mask_idx = 0;
        if (attention_mask_index(attn_mask, batch, q_head, query, key, &mask_idx)) {
            if (attn_mask->dtype == DTYPE_BOOL) {
                if (get_value_as_double(attn_mask, mask_idx) == 0.0) {
                    score = -INFINITY;
                }
            } else {
                score += get_value_as_double(attn_mask, mask_idx);
            }
        } else {
            score = -INFINITY;
        }
    }

    if (is_causal && key > query) {
        score = -INFINITY;
    }
    return score;
}

void attention_forward(const Tensor* Q, const Tensor* K, const Tensor* V,
                       const Tensor* attn_mask, Tensor* Y,
                       int q_num_heads, int kv_num_heads,
                       float scale, int is_causal, float softcap) {
    if (!Q || !K || !V || !Y) return;
    if (!Q->data || !K->data || !V->data || !Y->data) return;
    if (Q->ndim != 4 || K->ndim != 4 || V->ndim != 4 || Y->ndim != 4) return;

    int batch_size = Q->shape[0];
    int q_heads = Q->shape[1];
    int q_seq = Q->shape[2];
    int head_size = Q->shape[3];
    int kv_heads = K->shape[1];
    int kv_seq = K->shape[2];
    int v_head_size = V->shape[3];
    if (q_num_heads > 0 && q_num_heads != q_heads) return;
    if (kv_num_heads > 0 && kv_num_heads != kv_heads) return;
    if (K->shape[0] != batch_size || V->shape[0] != batch_size) return;
    if (K->shape[3] != head_size || V->shape[1] != kv_heads || V->shape[2] != kv_seq) return;
    if (Y->shape[0] != batch_size || Y->shape[1] != q_heads || Y->shape[2] != q_seq || Y->shape[3] != v_head_size) return;
    if (batch_size <= 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 || head_size <= 0) return;
    if (q_seq <= 0 || v_head_size <= 0) return;
    if (kv_seq <= 0) {
        for (size_t i = 0; i < Y->size; ++i) set_tensor_value_from_float(Y, i, 0.0);
        return;
    }

    double score_scale = scale >= 0.0f ? (double)scale : 1.0 / sqrt((double)head_size);
    double cap = softcap > 0.0f ? (double)softcap : 0.0;
    int head_repeat = q_heads / kv_heads;
    size_t total_rows = (size_t)batch_size * (size_t)q_heads * (size_t)q_seq;

    #pragma omp parallel for collapse(3) if(total_rows * (size_t)kv_seq * (size_t)head_size >= 16384)
    for (int batch = 0; batch < batch_size; ++batch) {
        for (int q_head = 0; q_head < q_heads; ++q_head) {
            for (int query = 0; query < q_seq; ++query) {
                double stack_scores[256];
                double* scores = (kv_seq <= 256)
                    ? stack_scores
                    : (double*)malloc((size_t)kv_seq * sizeof(double));
                if (!scores) continue;

                int kv_head = q_head / head_repeat;
                double max_score = -INFINITY;
                int has_nan = 0;
                for (int key = 0; key < kv_seq; ++key) {
                    double s = attention_score_with_bias(Q, K, attn_mask, batch, q_head, kv_head,
                                                         query, key, head_size, q_seq, kv_seq,
                                                         score_scale, is_causal, cap);
                    scores[key] = s;
                    if (isnan(s)) {
                        has_nan = 1;
                    } else if (s > max_score) {
                        max_score = s;
                    }
                }

                size_t y_base = (((size_t)batch * (size_t)q_heads + (size_t)q_head) * (size_t)q_seq + (size_t)query)
                              * (size_t)v_head_size;

                if (has_nan) {
                    for (int vd = 0; vd < v_head_size; ++vd) {
                        set_tensor_value_from_float(Y, y_base + (size_t)vd, NAN);
                    }
                    if (scores != stack_scores) free(scores);
                    continue;
                }

                if (max_score == -INFINITY) {
                    for (int vd = 0; vd < v_head_size; ++vd) {
                        set_tensor_value_from_float(Y, y_base + (size_t)vd, 0.0);
                    }
                    if (scores != stack_scores) free(scores);
                    continue;
                }

                double denom = 0.0;
                for (int key = 0; key < kv_seq; ++key) {
                    double w = (scores[key] == -INFINITY) ? 0.0 : exp(scores[key] - max_score);
                    scores[key] = w;
                    denom += w;
                }
                double inv_denom = (denom > 0.0) ? (1.0 / denom) : 0.0;
                for (int key = 0; key < kv_seq; ++key) {
                    scores[key] *= inv_denom;
                }

                size_t v_head_base = ((size_t)batch * (size_t)kv_heads + (size_t)kv_head)
                                   * (size_t)kv_seq * (size_t)v_head_size;
                for (int vd = 0; vd < v_head_size; ++vd) {
                    double sum = 0.0;
                    for (int key = 0; key < kv_seq; ++key) {
                        size_t v_idx = v_head_base + (size_t)key * (size_t)v_head_size + (size_t)vd;
                        sum += scores[key] * get_value_as_double(V, v_idx);
                    }
                    set_tensor_value_from_float(Y, y_base + (size_t)vd, sum);
                }

                if (scores != stack_scores) free(scores);
            }
        }
    }
}
