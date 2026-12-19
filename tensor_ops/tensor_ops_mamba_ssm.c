#include "internal/fast_math.h"

static inline size_t mamba_bdl_index(int channel_last, int b, int d, int t, int D, int L) {
    if (channel_last) {
        return ((size_t)b * (size_t)L + (size_t)t) * (size_t)D + (size_t)d;
    }
    return ((size_t)b * (size_t)D + (size_t)d) * (size_t)L + (size_t)t;
}

static inline size_t mamba_bc_index(const Tensor* bc, int channel_last, int b, int g, int n, int t, int G, int N, int L) {
    if (bc->ndim == 3) {
        if (channel_last) {
            return ((size_t)b * (size_t)L + (size_t)t) * (size_t)N + (size_t)n;
        }
        return ((size_t)b * (size_t)N + (size_t)n) * (size_t)L + (size_t)t;
    }
    if (channel_last) {
        return (((size_t)b * (size_t)L + (size_t)t) * (size_t)G + (size_t)g) * (size_t)N + (size_t)n;
    }
    return (((size_t)b * (size_t)G + (size_t)g) * (size_t)N + (size_t)n) * (size_t)L + (size_t)t;
}

TENSOR_TARGET_CLONES
static inline float mamba_step_state_f32(
    float* __restrict h_state,
    const float* __restrict a_row,
    const float* __restrict b_vec,
    const float* __restrict c_vec,
    float dt_val,
    float dt_u,
    int N
) {
    float y_acc = 0.0f;
    for (int n = 0; n < N; ++n) {
        float dA = fast_expf_ieee(dt_val * a_row[n]);
        float hn = dA * h_state[n] + dt_u * b_vec[n];
        h_state[n] = hn;
        y_acc += hn * c_vec[n];
    }
    return y_acc;
}

void mamba_selective_scan_forward(const Tensor* u, const Tensor* delta,
                                  const Tensor* A, const Tensor* B_ssm, const Tensor* C_ssm,
                                  const Tensor* D_skip, const Tensor* z,
                                  const Tensor* delta_bias, const Tensor* past_state,
                                  Tensor* out, Tensor* present_state,
                                  int delta_softplus, int channel_last) {
    if (!u || !delta || !A || !B_ssm || !C_ssm || !out) return;
    if (!u->data || !delta->data || !A->data || !B_ssm->data || !C_ssm->data || !out->data) return;
    if (u->ndim != 3 || delta->ndim != 3 || A->ndim != 2 || out->ndim != 3) return;
    if ((B_ssm->ndim != 3 && B_ssm->ndim != 4) || C_ssm->ndim != B_ssm->ndim) return;

    int B = u->shape[0];
    int D = channel_last ? u->shape[2] : u->shape[1];
    int L = channel_last ? u->shape[1] : u->shape[2];
    int N = A->shape[1];
    if (B <= 0 || D <= 0 || L < 0 || N <= 0 || A->shape[0] != D) return;

    int G = 1;
    if (B_ssm->ndim == 4) {
        G = channel_last ? B_ssm->shape[2] : B_ssm->shape[1];
        if (G <= 0 || (D % G) != 0) return;
    }
    int group_width = D / G;

    int has_d = (D_skip && D_skip->data && D_skip->size >= (size_t)D);
    int has_z = (z && z->data && z->size == u->size);
    int has_db = (delta_bias && delta_bias->data && delta_bias->size >= (size_t)D);
    int has_past = (past_state && past_state->data && past_state->size == (size_t)B * (size_t)D * (size_t)N);
    int has_pres = (present_state && present_state->data && present_state->size == (size_t)B * (size_t)D * (size_t)N);

    int fast_f32 = (
        u->dtype == DTYPE_FLOAT32 && delta->dtype == DTYPE_FLOAT32 && A->dtype == DTYPE_FLOAT32
        && B_ssm->dtype == DTYPE_FLOAT32 && C_ssm->dtype == DTYPE_FLOAT32 && out->dtype == DTYPE_FLOAT32
        && (!has_d || D_skip->dtype == DTYPE_FLOAT32)
        && (!has_z || z->dtype == DTYPE_FLOAT32)
        && (!has_db || delta_bias->dtype == DTYPE_FLOAT32)
        && (!has_past || past_state->dtype == DTYPE_FLOAT32)
        && (!has_pres || present_state->dtype == DTYPE_FLOAT32)
    );

    #pragma omp parallel for collapse(2) if((size_t)B * (size_t)D * (size_t)(L > 0 ? L : 1) * (size_t)N >= 16384)
    for (int b = 0; b < B; ++b) {
        for (int d = 0; d < D; ++d) {
            float stack_h[256];
            float stack_bv[256];
            float stack_cv[256];
            float* h_state = (N <= 256) ? stack_h : (float*)malloc((size_t)N * sizeof(float));
            float* b_vec = (N <= 256) ? stack_bv : (float*)malloc((size_t)N * sizeof(float));
            float* c_vec = (N <= 256) ? stack_cv : (float*)malloc((size_t)N * sizeof(float));
            if (!h_state || !b_vec || !c_vec) {
                if (h_state && h_state != stack_h) free(h_state);
                if (b_vec && b_vec != stack_bv) free(b_vec);
                if (c_vec && c_vec != stack_cv) free(c_vec);
                continue;
            }

            size_t state_base = ((size_t)b * (size_t)D + (size_t)d) * (size_t)N;
            if (has_past) {
                if (fast_f32) {
                    memcpy(h_state, (const float*)past_state->data + state_base, (size_t)N * sizeof(float));
                } else {
                    for (int n = 0; n < N; ++n) h_state[n] = get_value_as_float(past_state, state_base + (size_t)n);
                }
            } else {
                memset(h_state, 0, (size_t)N * sizeof(float));
            }

            float d_val = has_d ? (fast_f32 ? ((const float*)D_skip->data)[d] : get_value_as_float(D_skip, (size_t)d)) : 0.0f;
            float db_val = has_db ? (fast_f32 ? ((const float*)delta_bias->data)[d] : get_value_as_float(delta_bias, (size_t)d)) : 0.0f;
            int g = d / group_width;
            size_t a_base = (size_t)d * (size_t)N;

            if (fast_f32) {
                const float* up = (const float*)u->data;
                const float* dp = (const float*)delta->data;
                const float* a_row = (const float*)A->data + a_base;
                const float* bp = (const float*)B_ssm->data;
                const float* cp = (const float*)C_ssm->data;
                const float* zp = has_z ? (const float*)z->data : NULL;
                float* op = (float*)out->data;

                for (int t = 0; t < L; ++t) {
                    size_t io_idx = mamba_bdl_index(channel_last, b, d, t, D, L);
                    float u_t = up[io_idx];
                    float dt_raw = dp[io_idx] + db_val;
                    float dt_t = delta_softplus ? fast_softplusf_ieee(dt_raw) : dt_raw;
                    float dt_u = dt_t * u_t;

                    if (channel_last) {
                        size_t bc_off = (B_ssm->ndim == 3)
                            ? (((size_t)b * (size_t)L + (size_t)t) * (size_t)N)
                            : ((((size_t)b * (size_t)L + (size_t)t) * (size_t)G + (size_t)g) * (size_t)N);
                        float y_t = mamba_step_state_f32(h_state, a_row, bp + bc_off, cp + bc_off, dt_t, dt_u, N) + d_val * u_t;
                        if (zp) y_t *= fast_swishf_ieee(zp[io_idx], 1.0f);
                        op[io_idx] = y_t;
                    } else {
                        for (int n = 0; n < N; ++n) {
                            size_t bc_idx = mamba_bc_index(B_ssm, 0, b, g, n, t, G, N, L);
                            b_vec[n] = bp[bc_idx];
                            c_vec[n] = cp[bc_idx];
                        }
                        float y_t = mamba_step_state_f32(h_state, a_row, b_vec, c_vec, dt_t, dt_u, N) + d_val * u_t;
                        if (zp) y_t *= fast_swishf_ieee(zp[io_idx], 1.0f);
                        op[io_idx] = y_t;
                    }
                }
            } else {
                float stack_ar[256];
                float* a_row = (N <= 256) ? stack_ar : (float*)malloc((size_t)N * sizeof(float));
                if (a_row) {
                    for (int n = 0; n < N; ++n) a_row[n] = get_value_as_float(A, a_base + (size_t)n);
                    for (int t = 0; t < L; ++t) {
                        size_t io_idx = mamba_bdl_index(channel_last, b, d, t, D, L);
                        float u_t = get_value_as_float(u, io_idx);
                        float dt_raw = get_value_as_float(delta, io_idx) + db_val;
                        float dt_t = delta_softplus ? fast_softplusf_ieee(dt_raw) : dt_raw;
                        for (int n = 0; n < N; ++n) {
                            size_t bc_idx = mamba_bc_index(B_ssm, channel_last, b, g, n, t, G, N, L);
                            b_vec[n] = get_value_as_float(B_ssm, bc_idx);
                            c_vec[n] = get_value_as_float(C_ssm, bc_idx);
                        }
                        float y_t = mamba_step_state_f32(h_state, a_row, b_vec, c_vec, dt_t, dt_t * u_t, N) + d_val * u_t;
                        if (has_z) {
                            float z_t = get_value_as_float(z, io_idx);
                            y_t *= fast_swishf_ieee(z_t, 1.0f);
                        }
                        set_tensor_value_from_float(out, io_idx, (double)y_t);
                    }
                    if (a_row != stack_ar) free(a_row);
                }
            }

            if (has_pres) {
                if (fast_f32) {
                    memcpy((float*)present_state->data + state_base, h_state, (size_t)N * sizeof(float));
                } else {
                    for (int n = 0; n < N; ++n) {
                        set_tensor_value_from_float(present_state, state_base + (size_t)n, (double)h_state[n]);
                    }
                }
            }

            if (h_state != stack_h) free(h_state);
            if (b_vec != stack_bv) free(b_vec);
            if (c_vec != stack_cv) free(c_vec);
        }
    }
}
