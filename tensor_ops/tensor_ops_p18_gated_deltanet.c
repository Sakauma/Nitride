#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "internal/otplan_ctx.h"
#include "internal/otplan_dyn_shape.h"

static inline double p18_silu_d(double x) {
    if (isnan(x)) return NAN;
    if (x < -100.0) return 0.0;
    if (x > 100.0) return x;
    return x / (1.0 + exp(-x));
}

static inline double p18_sigmoid_d(double x) {
    if (isnan(x)) return NAN;
    return (x >= 0.0) ? (1.0 / (1.0 + exp(-x))) : (exp(x) / (1.0 + exp(x)));
}

static inline double p18_softplus_d(double x) {
    if (isnan(x)) return NAN;
    if (x > 30.0) return x;
    if (x < -40.0) return exp(x);
    return (x > 0.0 ? x : 0.0) + log1p(exp(-fabs(x)));
}

void gated_deltanet_forward(
    const Tensor* qkv, const Tensor* z,
    const Tensor* b_gate, const Tensor* a_gate,
    const Tensor* conv_weight, const Tensor* conv_bias,
    const Tensor* A_log, const Tensor* dt_bias,
    const Tensor* norm_weight,
    const Tensor* past_conv_state, const Tensor* past_ssm_state,
    Tensor* output, Tensor* present_conv_state, Tensor* present_ssm_state,
    int num_k_heads, int num_v_heads,
    int head_k_dim, int head_v_dim,
    int conv_kernel, float rms_eps
) {
    if (!qkv || !z || !b_gate || !a_gate || !conv_weight || !A_log || !norm_weight || !output) return;
    if (!qkv->data || !z->data || !b_gate->data || !a_gate->data || !conv_weight->data || !A_log->data || !norm_weight->data || !output->data) return;
    if (qkv->ndim != 3 || z->ndim != 3 || b_gate->ndim != 3 || a_gate->ndim != 3) return;
    if (num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0 || head_k_dim <= 0 || head_v_dim <= 0) return;

    int B = qkv->shape[0];
    int T = qkv->shape[1];
    int C_qkv = qkv->shape[2];
    int q_dim = num_k_heads * head_k_dim;
    int v_dim = num_v_heads * head_v_dim;
    if (B <= 0 || T <= 0 || C_qkv != (2 * q_dim + v_dim)) return;
    if (z->shape[0] != B || z->shape[1] != T || z->shape[2] != v_dim) return;
    if (b_gate->shape[0] != B || b_gate->shape[1] != T || b_gate->shape[2] != num_v_heads) return;
    if (a_gate->shape[0] != B || a_gate->shape[1] != T || a_gate->shape[2] != num_v_heads) return;
    if ((int)A_log->size < num_v_heads || (int)norm_weight->size < head_v_dim) return;

    int K = conv_kernel > 0 ? conv_kernel : (conv_weight->ndim >= 1 ? conv_weight->shape[conv_weight->ndim - 1] : 0);
    if (K <= 0 || (int)conv_weight->size < C_qkv * K) return;
    int st_len = (K > 1) ? (K - 1) : 0;

    int has_cb = (conv_bias && conv_bias->data && (int)conv_bias->size >= C_qkv) ? 1 : 0;
    int has_dtb = (dt_bias && dt_bias->data && (int)dt_bias->size >= num_v_heads) ? 1 : 0;
    int has_pconv = (st_len > 0 && past_conv_state && past_conv_state->data &&
                     (int)past_conv_state->size >= B * C_qkv * st_len) ? 1 : 0;
    int has_nconv = (st_len > 0 && present_conv_state && present_conv_state->data &&
                     (int)present_conv_state->size >= B * C_qkv * st_len) ? 1 : 0;
    size_t ssm_head_elems = (size_t)head_k_dim * (size_t)head_v_dim;
    size_t ssm_tot_elems = (size_t)B * (size_t)num_v_heads * ssm_head_elems;
    int has_pssm = (past_ssm_state && past_ssm_state->data && past_ssm_state->size >= ssm_tot_elems) ? 1 : 0;
    int has_nssm = (present_ssm_state && present_ssm_state->data && present_ssm_state->size >= ssm_tot_elems) ? 1 : 0;

    size_t bt = (size_t)B * (size_t)T;
    double* conv_act = (double*)malloc(bt * (size_t)C_qkv * sizeof(double));
    double* q_hat = (double*)malloc(bt * (size_t)q_dim * sizeof(double));
    double* k_hat = (double*)malloc(bt * (size_t)q_dim * sizeof(double));
    if (!conv_act || !q_hat || !k_hat) {
        free(conv_act);
        free(q_hat);
        free(k_hat);
        return;
    }

    size_t total_bc = (size_t)B * (size_t)C_qkv;
    #pragma omp parallel for if(total_bc * (size_t)T >= 4096)
    for (size_t bc = 0; bc < total_bc; ++bc) {
        int b = (int)(bc / (size_t)C_qkv);
        int c = (int)(bc % (size_t)C_qkv);
        double hist_stk[16];
        double* hist = (st_len <= 16) ? hist_stk : (double*)malloc((size_t)st_len * sizeof(double));
        if (!hist && st_len > 0) continue;
        size_t pc_base = bc * (size_t)st_len;
        for (int s = 0; s < st_len; ++s) {
            hist[s] = has_pconv ? get_value_as_double(past_conv_state, pc_base + (size_t)s) : 0.0;
        }
        double cb_val = has_cb ? get_value_as_double(conv_bias, (size_t)c) : 0.0;
        size_t w_base = (size_t)c * (size_t)K;
        for (int t = 0; t < T; ++t) {
            double acc = cb_val;
            for (int j = 0; j < K; ++j) {
                int p = t + j;
                double xv = (p < st_len)
                    ? hist[p]
                    : get_value_as_double(qkv, ((size_t)b * (size_t)T + (size_t)(p - st_len)) * (size_t)C_qkv + (size_t)c);
                acc += xv * get_value_as_double(conv_weight, w_base + (size_t)j);
            }
            conv_act[((size_t)b * (size_t)T + (size_t)t) * (size_t)C_qkv + (size_t)c] = p18_silu_d(acc);
        }
        if (has_nconv) {
            for (int s = 0; s < st_len; ++s) {
                int p = T + s;
                double sv = (p < st_len)
                    ? hist[p]
                    : get_value_as_double(qkv, ((size_t)b * (size_t)T + (size_t)(p - st_len)) * (size_t)C_qkv + (size_t)c);
                set_tensor_value_from_float(present_conv_state, pc_base + (size_t)s, sv);
            }
        }
        if (hist != hist_stk) free(hist);
    }

    double eps_d = (double)rms_eps;
    double inv_sqrt_dk = 1.0 / sqrt((double)head_k_dim);
    size_t total_bthk = bt * (size_t)num_k_heads;
    #pragma omp parallel for if(total_bthk * (size_t)head_k_dim >= 4096)
    for (size_t idx = 0; idx < total_bthk; ++idx) {
        int hk = (int)(idx % (size_t)num_k_heads);
        size_t bt_i = idx / (size_t)num_k_heads;
        const double* q_src = conv_act + bt_i * (size_t)C_qkv + (size_t)(hk * head_k_dim);
        const double* k_src = conv_act + bt_i * (size_t)C_qkv + (size_t)(q_dim + hk * head_k_dim);
        double sq_q = 0.0, sq_k = 0.0;
        for (int d = 0; d < head_k_dim; ++d) {
            sq_q += q_src[d] * q_src[d];
            sq_k += k_src[d] * k_src[d];
        }
        double sc_q = inv_sqrt_dk / sqrt(sq_q + eps_d);
        double sc_k = 1.0 / sqrt(sq_k + eps_d);
        double* q_dst = q_hat + idx * (size_t)head_k_dim;
        double* k_dst = k_hat + idx * (size_t)head_k_dim;
        for (int d = 0; d < head_k_dim; ++d) {
            q_dst[d] = q_src[d] * sc_q;
            k_dst[d] = k_src[d] * sc_k;
        }
    }

    int group = num_v_heads / num_k_heads;
    size_t total_bhv = (size_t)B * (size_t)num_v_heads;
    #pragma omp parallel for if(total_bhv * ssm_head_elems >= 4096)
    for (size_t bhv = 0; bhv < total_bhv; ++bhv) {
        int b = (int)(bhv / (size_t)num_v_heads);
        int hv = (int)(bhv % (size_t)num_v_heads);
        int hk = hv / group;
        double* S = (double*)malloc(ssm_head_elems * sizeof(double));
        double* o_vec = (double*)malloc((size_t)head_v_dim * sizeof(double));
        if (!S || !o_vec) {
            free(S);
            free(o_vec);
            continue;
        }
        size_t ssm_base = bhv * ssm_head_elems;
        if (has_pssm) {
            for (size_t i = 0; i < ssm_head_elems; ++i) S[i] = get_value_as_double(past_ssm_state, ssm_base + i);
        } else {
            memset(S, 0, ssm_head_elems * sizeof(double));
        }
        double exp_A = exp(get_value_as_double(A_log, (size_t)hv));
        double dtb_v = has_dtb ? get_value_as_double(dt_bias, (size_t)hv) : 0.0;

        for (int t = 0; t < T; ++t) {
            size_t bt_i = (size_t)b * (size_t)T + (size_t)t;
            size_t g_idx = bt_i * (size_t)num_v_heads + (size_t)hv;
            double beta = p18_sigmoid_d(get_value_as_double(b_gate, g_idx));
            double a_val = get_value_as_double(a_gate, g_idx) + dtb_v;
            double alpha = exp(-exp_A * p18_softplus_d(a_val));
            const double* qh = q_hat + (bt_i * (size_t)num_k_heads + (size_t)hk) * (size_t)head_k_dim;
            const double* kh = k_hat + (bt_i * (size_t)num_k_heads + (size_t)hk) * (size_t)head_k_dim;
            const double* vh = conv_act + bt_i * (size_t)C_qkv + (size_t)(2 * q_dim + hv * head_v_dim);

            for (int m = 0; m < head_v_dim; ++m) {
                double kv_mem = 0.0;
                for (int d = 0; d < head_k_dim; ++d) {
                    size_t si = (size_t)d * (size_t)head_v_dim + (size_t)m;
                    double sv = S[si] * alpha;
                    S[si] = sv;
                    kv_mem += sv * kh[d];
                }
                double delta_m = beta * (vh[m] - kv_mem);
                double o_m = 0.0;
                for (int d = 0; d < head_k_dim; ++d) {
                    size_t si = (size_t)d * (size_t)head_v_dim + (size_t)m;
                    double sv = S[si] + kh[d] * delta_m;
                    S[si] = sv;
                    o_m += sv * qh[d];
                }
                o_vec[m] = o_m;
            }

            double rms_sq = 0.0;
            for (int m = 0; m < head_v_dim; ++m) rms_sq += o_vec[m] * o_vec[m];
            double inv_rms = 1.0 / sqrt(rms_sq / (double)head_v_dim + eps_d);
            size_t out_base = bt_i * (size_t)v_dim + (size_t)(hv * head_v_dim);
            for (int m = 0; m < head_v_dim; ++m) {
                double nw = get_value_as_double(norm_weight, (size_t)m);
                double zv = get_value_as_double(z, out_base + (size_t)m);
                set_tensor_value_from_float(output, out_base + (size_t)m, (o_vec[m] * inv_rms * nw) * p18_silu_d(zv));
            }
        }
        if (has_nssm) {
            for (size_t i = 0; i < ssm_head_elems; ++i) {
                set_tensor_value_from_float(present_ssm_state, ssm_base + i, S[i]);
            }
        }
        free(S);
        free(o_vec);
    }

    free(conv_act);
    free(q_hat);
    free(k_hat);
}

size_t otplan_recurrent_state_bytes(const void* handle) {
    const OTPlanContext* ctx = (const OTPlanContext*)handle;
    if (!ctx) return 0;
    size_t total = 0;
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        const OTPlanStateBinding* sb = &ctx->states[i];
        if (sb->kind != OTPLAN_STORAGE_PERSISTENT_STATE) continue;
        int ps = sb->past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots) continue;
        size_t elems = (!ctx->is_hibernated && ctx->slots[ps].size > 0) ? ctx->slots[ps].size : ctx->init_sizes[ps];
        size_t nb = elems * otplan_dt_itemsize(ctx->slots[ps].dtype);
        if (nb > sb->cap_bytes) nb = sb->cap_bytes;
        total += nb;
    }
    return total;
}

int otplan_export_recurrent_state(const void* handle, void* out_buf, size_t buf_cap) {
    const OTPlanContext* ctx = (const OTPlanContext*)handle;
    if (!ctx || ctx->is_hibernated) return 0;
    size_t needed = otplan_recurrent_state_bytes(handle);
    if (needed == 0) return 1;
    if (!out_buf || buf_cap < needed) return 0;
    uint8_t* dst = (uint8_t*)out_buf;
    size_t off = 0;
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        const OTPlanStateBinding* sb = &ctx->states[i];
        if (sb->kind != OTPLAN_STORAGE_PERSISTENT_STATE || !sb->buf) continue;
        int ps = sb->past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots) continue;
        size_t elems = ctx->slots[ps].size > 0 ? ctx->slots[ps].size : ctx->init_sizes[ps];
        size_t nb = elems * otplan_dt_itemsize(ctx->slots[ps].dtype);
        if (nb > sb->cap_bytes) nb = sb->cap_bytes;
        if (nb > 0) {
            memcpy(dst + off, sb->buf, nb);
            off += nb;
        }
    }
    return (off == needed) ? 1 : 0;
}

int otplan_import_recurrent_state(void* handle, const void* in_buf, size_t buf_size) {
    OTPlanContext* ctx = (OTPlanContext*)handle;
    if (!ctx) return 0;
    if (ctx->is_hibernated && !otplan_wake(ctx, 1)) return 0;
    size_t needed = otplan_recurrent_state_bytes(handle);
    if (needed == 0) return 1;
    if (!in_buf || buf_size < needed) return 0;
    const uint8_t* src = (const uint8_t*)in_buf;
    size_t off = 0;
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        OTPlanStateBinding* sb = &ctx->states[i];
        if (sb->kind != OTPLAN_STORAGE_PERSISTENT_STATE || !sb->buf) continue;
        int ps = sb->past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots) continue;
        size_t elems = ctx->slots[ps].size > 0 ? ctx->slots[ps].size : ctx->init_sizes[ps];
        size_t nb = elems * otplan_dt_itemsize(ctx->slots[ps].dtype);
        if (nb > sb->cap_bytes) nb = sb->cap_bytes;
        if (nb > 0) {
            memcpy(sb->buf, src + off, nb);
            off += nb;
        }
    }
    return (off == needed) ? 1 : 0;
}
