#include "tensor_ops_internal.h"

void linear_attention_forward(const Tensor* query, const Tensor* key, const Tensor* value,
                              const Tensor* past_state, const Tensor* decay, const Tensor* beta,
                              Tensor* output, Tensor* present_state,
                              int q_num_heads, int kv_num_heads,
                              float scale, int update_rule) {
    if (!query || !key || !value || !output) return;
    if (!query->data || !key->data || !value->data || !output->data) return;
    if (query->ndim != 3 || key->ndim != 3 || value->ndim != 3 || output->ndim != 3) return;
    if (q_num_heads <= 0 || kv_num_heads <= 0 || q_num_heads % kv_num_heads != 0) return;
    if (update_rule < 0 || update_rule > 3) return;

    int B = query->shape[0];
    int T = query->shape[1];
    int q_hidden = query->shape[2];
    int k_hidden = key->shape[2];
    int v_hidden = value->shape[2];
    if (B < 0 || T < 0 || q_hidden <= 0 || k_hidden <= 0 || v_hidden <= 0) return;
    if (key->shape[0] != B || key->shape[1] != T || value->shape[0] != B || value->shape[1] != T) return;
    if (q_hidden % q_num_heads != 0 || k_hidden % kv_num_heads != 0 || v_hidden % kv_num_heads != 0) return;

    int d_k = q_hidden / q_num_heads;
    if (k_hidden / kv_num_heads != d_k) return;
    int d_v = v_hidden / kv_num_heads;
    int group_size = q_num_heads / kv_num_heads;
    if (output->shape[0] != B || output->shape[1] != T || output->shape[2] != q_num_heads * d_v) return;

    int gating = (update_rule == 1 || update_rule == 3);
    int delta_corr = (update_rule == 2 || update_rule == 3);
    int decay_per_dim = 0;
    if (gating) {
        if (!decay || !decay->data || decay->ndim != 3) return;
        if (decay->shape[0] != B || decay->shape[1] != T) return;
        if (decay->shape[2] == kv_num_heads) decay_per_dim = 0;
        else if (decay->shape[2] == kv_num_heads * d_k) decay_per_dim = 1;
        else return;
    }
    int beta_broadcast = 0;
    if (delta_corr) {
        if (!beta || !beta->data || beta->ndim != 3) return;
        if (beta->shape[0] != B || beta->shape[1] != T) return;
        if (beta->shape[2] == 1) beta_broadcast = 1;
        else if (beta->shape[2] == kv_num_heads) beta_broadcast = 0;
        else return;
    }

    int has_past = (past_state != NULL && past_state->data != NULL);
    if (has_past) {
        if (past_state->ndim != 4 || past_state->shape[0] != B || past_state->shape[1] != kv_num_heads ||
            past_state->shape[2] != d_k || past_state->shape[3] != d_v) {
            return;
        }
    }
    int write_present = (present_state != NULL && present_state->data != NULL);
    if (write_present) {
        if (present_state->ndim != 4 || present_state->shape[0] != B || present_state->shape[1] != kv_num_heads ||
            present_state->shape[2] != d_k || present_state->shape[3] != d_v) {
            return;
        }
    }

    if (B == 0) return;
    float scale_val = (scale == 0.0f) ? (1.0f / sqrtf((float)d_k)) : scale;
    size_t state_elems = (size_t)d_k * (size_t)d_v;
    size_t work = (size_t)B * (size_t)kv_num_heads * (size_t)(T > 0 ? T : 1) * state_elems;

    #pragma omp parallel for collapse(2) if(work >= 16384)
    for (int b = 0; b < B; b++) {
        for (int h_kv = 0; h_kv < kv_num_heads; h_kv++) {
            float* state = (float*)malloc(state_elems * sizeof(float));
            float* k_t = (float*)malloc((size_t)d_k * sizeof(float));
            float* v_t = (float*)malloc((size_t)d_v * sizeof(float));
            float* q_t = (float*)malloc((size_t)d_k * sizeof(float));
            if (!state || !k_t || !v_t || !q_t) {
                free(state);
                free(k_t);
                free(v_t);
                free(q_t);
                continue;
            }

            size_t state_base = ((size_t)b * (size_t)kv_num_heads + (size_t)h_kv) * state_elems;
            if (has_past) {
                for (size_t idx = 0; idx < state_elems; idx++) {
                    state[idx] = get_value_as_float(past_state, state_base + idx);
                }
            } else {
                memset(state, 0, state_elems * sizeof(float));
            }

            for (int t = 0; t < T; t++) {
                size_t k_base = (((size_t)b * (size_t)T + (size_t)t) * (size_t)kv_num_heads + (size_t)h_kv) * (size_t)d_k;
                size_t v_base = (((size_t)b * (size_t)T + (size_t)t) * (size_t)kv_num_heads + (size_t)h_kv) * (size_t)d_v;
                for (int d = 0; d < d_k; d++) k_t[d] = get_value_as_float(key, k_base + (size_t)d);
                for (int m = 0; m < d_v; m++) v_t[m] = get_value_as_float(value, v_base + (size_t)m);

                if (gating) {
                    if (!decay_per_dim) {
                        size_t dec_idx = ((size_t)b * (size_t)T + (size_t)t) * (size_t)kv_num_heads + (size_t)h_kv;
                        float dec = expf(get_value_as_float(decay, dec_idx));
                        for (size_t idx = 0; idx < state_elems; idx++) {
                            state[idx] *= dec;
                        }
                    } else {
                        for (int d = 0; d < d_k; d++) {
                            float dec = expf(get_value_as_float(decay, k_base + (size_t)d));
                            float* s_row = state + (size_t)d * (size_t)d_v;
                            for (int m = 0; m < d_v; m++) {
                                s_row[m] *= dec;
                            }
                        }
                    }
                }

                if (delta_corr) {
                    size_t beta_idx = beta_broadcast
                        ? ((size_t)b * (size_t)T + (size_t)t)
                        : (((size_t)b * (size_t)T + (size_t)t) * (size_t)kv_num_heads + (size_t)h_kv);
                    float beta_val = get_value_as_float(beta, beta_idx);
                    for (int m = 0; m < d_v; m++) {
                        float retrieved = 0.0f;
                        for (int d = 0; d < d_k; d++) {
                            retrieved += state[(size_t)d * (size_t)d_v + (size_t)m] * k_t[d];
                        }
                        v_t[m] = beta_val * (v_t[m] - retrieved);
                    }
                }

                for (int d = 0; d < d_k; d++) {
                    float kd = k_t[d];
                    float* s_row = state + (size_t)d * (size_t)d_v;
                    for (int m = 0; m < d_v; m++) {
                        s_row[m] += kd * v_t[m];
                    }
                }

                for (int g = 0; g < group_size; g++) {
                    int h_q = h_kv * group_size + g;
                    size_t q_base = (((size_t)b * (size_t)T + (size_t)t) * (size_t)q_num_heads + (size_t)h_q) * (size_t)d_k;
                    size_t o_base = (((size_t)b * (size_t)T + (size_t)t) * (size_t)q_num_heads + (size_t)h_q) * (size_t)d_v;
                    for (int d = 0; d < d_k; d++) q_t[d] = get_value_as_float(query, q_base + (size_t)d);
                    for (int m = 0; m < d_v; m++) {
                        float acc = 0.0f;
                        for (int d = 0; d < d_k; d++) {
                            acc += q_t[d] * state[(size_t)d * (size_t)d_v + (size_t)m];
                        }
                        set_tensor_value_from_float(output, o_base + (size_t)m, (double)(scale_val * acc));
                    }
                }
            }

            if (write_present) {
                for (size_t idx = 0; idx < state_elems; idx++) {
                    set_tensor_value_from_float(present_state, state_base + idx, (double)state[idx]);
                }
            }

            free(state);
            free(k_t);
            free(v_t);
            free(q_t);
        }
    }
}
