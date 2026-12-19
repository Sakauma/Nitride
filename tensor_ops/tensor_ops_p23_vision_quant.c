#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "tensor_ops_internal.h"
#include "internal/fast_math.h"

static inline int p23_resolve_had_blk(int dim, int req_blk) {
    if (req_blk <= 1 || dim <= 1) return 1;
    int p = 1;
    while ((p << 1) <= req_blk && (p << 1) <= dim) {
        if ((dim % (p << 1)) == 0) p <<= 1;
        else break;
    }
    return ((req_blk & (req_blk - 1)) == 0 && (dim % req_blk) == 0) ? req_blk : p;
}

static inline void p23_fwht_f32(float* x, int dim, int blk) {
    if (blk <= 1 || (blk & (blk - 1)) != 0 || (dim % blk) != 0) return;
    float inv = 1.0f / sqrtf((float)blk);
    for (int off = 0; off < dim; off += blk) {
        float* v = x + off;
        for (int len = 1; len < blk; len <<= 1) {
            int step = len << 1;
            for (int i = 0; i < blk; i += step) {
                for (int j = 0; j < len; ++j) {
                    float a = v[i + j];
                    float b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < blk; ++i) v[i] *= inv;
    }
}

static inline float p23_round_tc_val(float v, int eff_tc) {
    if (eff_tc == VISION_TC_MODE_FP16_TC) return float16_to_float(float_to_float16(v));
    if (eff_tc == VISION_TC_MODE_BF16_TC) return bfloat16_to_float(float_to_bfloat16(v));
    return v;
}

static inline float p23_apply_act(float v, int act_mode) {
    if (act_mode == VISION_ACT_GELU_TANH) return fast_geluf_tanh_ieee(v);
    if (act_mode == VISION_ACT_GELU_ERF) return fast_geluf_exact_ieee(v);
    if (act_mode == VISION_ACT_SILU) return fast_swishf_ieee(v, 1.0f);
    return v;
}

static inline int8_t p23_s4_lo(uint8_t b) {
    uint8_t nib = b & 0x0FU;
    return (nib & 0x08U) ? (int8_t)(nib | 0xF0U) : (int8_t)nib;
}

static inline int8_t p23_s4_hi(uint8_t b) {
    uint8_t nib = (b >> 4) & 0x0FU;
    return (nib & 0x08U) ? (int8_t)(nib | 0xF0U) : (int8_t)nib;
}

void vision_quant_pack_int4_forward(
    const Tensor* W_f32,
    const Tensor* awq_scale,
    Tensor* W_q4_out,
    Tensor* W_scales_out,
    Tensor* inv_scale_out,
    int group_size,
    int hadamard_block
) {
    if (!W_f32 || !W_q4_out || !W_scales_out || !W_f32->data || !W_q4_out->data || !W_scales_out->data) return;
    if (W_f32->ndim != 2 || W_q4_out->dtype != DTYPE_UINT8) return;
    int N = W_f32->shape[0];
    int K = W_f32->shape[1];
    if (N <= 0 || K <= 0) return;
    int eff_gs = group_size > 0 ? group_size : 32;
    int n_grp = (K + eff_gs - 1) / eff_gs;
    int pk = (K + 1) / 2;
    if (W_q4_out->size < (size_t)N * (size_t)pk || W_scales_out->size < (size_t)N * (size_t)n_grp) return;
    int has_awq = (awq_scale && awq_scale->data && awq_scale->size >= (size_t)K);
    int eff_had = p23_resolve_had_blk(K, hadamard_block);

    if (inv_scale_out && inv_scale_out->data && inv_scale_out->size >= (size_t)K) {
        for (int k = 0; k < K; ++k) {
            double sv = has_awq ? get_value_as_double(awq_scale, (size_t)k) : 1.0;
            double inv_s = (fabs(sv) > 1e-12) ? (1.0 / sv) : 1.0;
            set_tensor_value_from_float(inv_scale_out, (size_t)k, inv_s);
        }
    }

    float* awq_buf = (float*)malloc((size_t)K * sizeof(float));
    if (!awq_buf) return;
    for (int k = 0; k < K; ++k) {
        double sv = has_awq ? get_value_as_double(awq_scale, (size_t)k) : 1.0;
        awq_buf[k] = (fabs(sv) > 1e-12) ? (float)sv : 1.0f;
    }

    uint8_t* q_base = (uint8_t*)W_q4_out->data;
    #pragma omp parallel for if((size_t)N * (size_t)K >= 16384)
    for (int n = 0; n < N; ++n) {
        float stack_row[512];
        float* row = (K <= 512) ? stack_row : (float*)malloc((size_t)K * sizeof(float));
        if (!row) continue;
        size_t w_off = (size_t)n * (size_t)K;
        for (int k = 0; k < K; ++k) {
            row[k] = (float)get_value_as_double(W_f32, w_off + (size_t)k) * awq_buf[k];
        }
        if (eff_had > 1) p23_fwht_f32(row, K, eff_had);

        uint8_t* q_row = q_base + (size_t)n * (size_t)pk;
        memset(q_row, 0, (size_t)pk);
        for (int g = 0; g < n_grp; ++g) {
            int k0 = g * eff_gs;
            int k1 = (k0 + eff_gs <= K) ? (k0 + eff_gs) : K;
            float amax = 0.0f;
            for (int k = k0; k < k1; ++k) {
                float av = fabsf(row[k]);
                if (av > amax) amax = av;
            }
            float sc = (amax > 1e-12f) ? (amax / 7.0f) : 1.0f;
            size_t s_idx = (size_t)n * (size_t)n_grp + (size_t)g;
            set_tensor_value_from_float(W_scales_out, s_idx, (double)sc);
            float sc_stored = (float)get_value_as_double(W_scales_out, s_idx);
            if (fabsf(sc_stored) <= 1e-15f) sc_stored = 1.0f;
            float inv_sc = 1.0f / sc_stored;
            for (int k = k0; k < k1; ++k) {
                int q = (int)lrintf(row[k] * inv_sc);
                if (q < -7) q = -7;
                if (q > 7) q = 7;
                uint8_t nib = (uint8_t)(q & 0x0F);
                if (k & 1) q_row[k >> 1] |= (uint8_t)(nib << 4);
                else q_row[k >> 1] |= nib;
            }
        }
        if (row != stack_row) free(row);
    }
    free(awq_buf);
}

void vision_linear_tc_forward(
    const Tensor* X,
    const Tensor* W_or_q4,
    const Tensor* W_scales,
    const Tensor* pre_scale,
    const Tensor* bias,
    Tensor* Y,
    int in_features,
    int out_features,
    int group_size,
    int hadamard_block,
    int act_mode,
    int tc_mode
) {
    if (!X || !W_or_q4 || !Y || !X->data || !W_or_q4->data || !Y->data) return;
    if (X->ndim < 2 || Y->ndim < 2) return;
    int K = in_features > 0 ? in_features : X->shape[X->ndim - 1];
    int N = out_features > 0 ? out_features : Y->shape[Y->ndim - 1];
    if (K <= 0 || N <= 0 || X->shape[X->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = X->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;

    int is_int4 = (W_or_q4->dtype == DTYPE_UINT8);
    int eff_gs = group_size > 0 ? group_size : 32;
    int n_grp = (K + eff_gs - 1) / eff_gs;
    int pk = (K + 1) / 2;
    if (is_int4) {
        if (!W_scales || !W_scales->data) return;
        if (W_or_q4->size < (size_t)N * (size_t)pk || W_scales->size < (size_t)N * (size_t)n_grp) return;
    } else {
        if (W_or_q4->size < (size_t)N * (size_t)K) return;
    }

    int eff_tc = tc_mode;
    if (eff_tc == VISION_TC_MODE_AUTO) {
        if (is_int4 || W_or_q4->dtype == DTYPE_FLOAT16) eff_tc = VISION_TC_MODE_FP16_TC;
        else if (W_or_q4->dtype == DTYPE_BFLOAT16) eff_tc = VISION_TC_MODE_BF16_TC;
        else eff_tc = VISION_TC_MODE_FP32;
    }
    int eff_had = p23_resolve_had_blk(K, hadamard_block);
    int has_pre = (pre_scale && pre_scale->data && pre_scale->size >= (size_t)K);
    int has_bias = (bias && bias->data && bias->size >= (size_t)N);

    float* x_prep = (float*)malloc(M * (size_t)K * sizeof(float));
    float* pre_f = has_pre ? (float*)malloc((size_t)K * sizeof(float)) : NULL;
    float* bias_f = has_bias ? (float*)malloc((size_t)N * sizeof(float)) : NULL;
    if (!x_prep || (has_pre && !pre_f) || (has_bias && !bias_f)) {
        free(x_prep); free(pre_f); free(bias_f);
        return;
    }
    if (has_pre) {
        for (int k = 0; k < K; ++k) pre_f[k] = (float)get_value_as_double(pre_scale, (size_t)k);
    }
    if (has_bias) {
        for (int n = 0; n < N; ++n) bias_f[n] = (float)get_value_as_double(bias, (size_t)n);
    }

    #pragma omp parallel for if(M * (size_t)K >= 16384)
    for (size_t m = 0; m < M; ++m) {
        float* xr = x_prep + m * (size_t)K;
        size_t xb = m * (size_t)K;
        if (X->dtype == DTYPE_FLOAT32) {
            const float* xs = (const float*)X->data + xb;
            if (has_pre) { for (int k = 0; k < K; ++k) xr[k] = xs[k] * pre_f[k]; }
            else memcpy(xr, xs, (size_t)K * sizeof(float));
        } else {
            for (int k = 0; k < K; ++k) {
                float v = (float)get_value_as_double(X, xb + (size_t)k);
                xr[k] = has_pre ? (v * pre_f[k]) : v;
            }
        }
        if (eff_had > 1) p23_fwht_f32(xr, K, eff_had);
        if (eff_tc != VISION_TC_MODE_FP32) {
            for (int k = 0; k < K; ++k) xr[k] = p23_round_tc_val(xr[k], eff_tc);
        }
    }

    float* w_deq = (float*)malloc((size_t)N * (size_t)K * sizeof(float));
    if (!w_deq) {
        free(x_prep); free(pre_f); free(bias_f);
        return;
    }

    #pragma omp parallel for if((size_t)N * (size_t)K >= 16384)
    for (int n = 0; n < N; ++n) {
        float* wr = w_deq + (size_t)n * (size_t)K;
        if (is_int4) {
            const uint8_t* qr = (const uint8_t*)W_or_q4->data + (size_t)n * (size_t)pk;
            for (int g = 0; g < n_grp; ++g) {
                int k0 = g * eff_gs;
                int k1 = (k0 + eff_gs <= K) ? (k0 + eff_gs) : K;
                float sc = (float)get_value_as_double(W_scales, (size_t)n * (size_t)n_grp + (size_t)g);
                for (int k = k0; k < k1; ++k) {
                    uint8_t bv = qr[k >> 1];
                    int8_t qv = (k & 1) ? p23_s4_hi(bv) : p23_s4_lo(bv);
                    wr[k] = p23_round_tc_val((float)qv * sc, eff_tc);
                }
            }
        } else if (W_or_q4->dtype == DTYPE_FLOAT32) {
            const float* ws = (const float*)W_or_q4->data + (size_t)n * (size_t)K;
            if (eff_tc == VISION_TC_MODE_FP32) memcpy(wr, ws, (size_t)K * sizeof(float));
            else { for (int k = 0; k < K; ++k) wr[k] = p23_round_tc_val(ws[k], eff_tc); }
        } else {
            size_t wb = (size_t)n * (size_t)K;
            for (int k = 0; k < K; ++k) wr[k] = p23_round_tc_val((float)get_value_as_double(W_or_q4, wb + (size_t)k), eff_tc);
        }
    }

    int y_f32 = (Y->dtype == DTYPE_FLOAT32);
    float* yp = y_f32 ? (float*)Y->data : NULL;
    #pragma omp parallel for collapse(2) if(M * (size_t)N * (size_t)K >= 32768)
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const float* xr = x_prep + m * (size_t)K;
            const float* wr = w_deq + (size_t)n * (size_t)K;
            float acc = has_bias ? bias_f[n] : 0.0f;
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                acc += xr[k] * wr[k] + xr[k + 1] * wr[k + 1] + xr[k + 2] * wr[k + 2] + xr[k + 3] * wr[k + 3];
            }
            for (; k < K; ++k) acc += xr[k] * wr[k];
            float out_v = p23_apply_act(acc, act_mode);
            if (y_f32) yp[m * (size_t)N + (size_t)n] = out_v;
            else set_tensor_value_from_float(Y, m * (size_t)N + (size_t)n, (double)out_v);
        }
    }

    free(w_deq);
    free(x_prep);
    free(pre_f);
    free(bias_f);
}
