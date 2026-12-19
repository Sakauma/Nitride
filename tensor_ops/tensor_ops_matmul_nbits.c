#include "tensor_ops_internal.h"
#include "internal/fast_math.h"
#include "internal/q4k_common.h"

static inline float nbits_read_zp(const Tensor* zp, int N, int n_blocks, int bits, int n, int blk) {
    float def_zp = (bits == 4) ? 8.0f : 128.0f;
    if (!zp || !zp->data || zp->size == 0) return def_zp;
    size_t total_blocks = (size_t)N * (size_t)n_blocks;
    if (bits == 4 && zp->dtype == DTYPE_UINT8) {
        size_t packed_cols = (size_t)((n_blocks + 1) / 2);
        if (zp->size == (size_t)N * packed_cols && zp->size != total_blocks) {
            const uint8_t* zp_row = ((const uint8_t*)zp->data) + (size_t)n * packed_cols;
            uint8_t byte_v = zp_row[blk >> 1];
            uint8_t nib = (blk & 1) ? ((byte_v >> 4) & 0x0FU) : (byte_v & 0x0FU);
            return (float)nib;
        }
    }
    size_t idx = (size_t)n * (size_t)n_blocks + (size_t)blk;
    if (idx < zp->size) return get_value_as_float(zp, idx);
    return def_zp;
}

TENSOR_TARGET_CLONES static double nbits_dot_b4_f32(const float* a_blk, const uint8_t* q_blk, double zp, int valid_k) {
    double acc = 0.0;
    int pairs = valid_k >> 1;
    for (int j = 0; j < pairs; ++j) {
        uint8_t bv = q_blk[j];
        double q0 = (double)(bv & 0x0FU) - zp;
        double q1 = (double)((bv >> 4) & 0x0FU) - zp;
        acc += (double)a_blk[2 * j] * q0 + (double)a_blk[2 * j + 1] * q1;
    }
    if (valid_k & 1) {
        acc += (double)a_blk[valid_k - 1] * ((double)(q_blk[pairs] & 0x0FU) - zp);
    }
    return acc;
}

TENSOR_TARGET_CLONES static double nbits_dot_b8_f32(const float* a_blk, const uint8_t* q_blk, double zp, int valid_k) {
    double acc = 0.0;
    for (int j = 0; j < valid_k; ++j) {
        acc += (double)a_blk[j] * ((double)q_blk[j] - zp);
    }
    return acc;
}

void matmul_nbits_forward(const Tensor* A, const Tensor* B_quant,
                          const Tensor* scales, const Tensor* zero_points,
                          const Tensor* bias, Tensor* Y,
                          int K, int N, int block_size, int bits) {
    if (!A || !B_quant || !scales || !Y) return;
    if (!A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || K <= 0 || N <= 0 || block_size <= 0) return;
    if (bits != 4 && bits != 8) return;
    if (B_quant->dtype != DTYPE_UINT8) return;
    if (A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    if (q4k_is_superblock_tensor(B_quant, scales, zero_points, K, N, block_size, bits)) {
        matmul_nbits_q4k_forward(A, B_quant, scales, bias, Y, K, N);
        return;
    }
    if (q3k_is_superblock_tensor(B_quant, scales, zero_points, K, N, block_size, bits)) {
        matmul_nbits_q3k_forward(A, B_quant, scales, bias, Y, K, N);
        return;
    }
    if (iq4nl_is_block_tensor(B_quant, scales, zero_points, K, N, block_size, bits)) {
        matmul_nbits_iq4nl_forward(A, B_quant, scales, bias, Y, K, N);
        return;
    }

    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;

    int n_blocks = (K + block_size - 1) / block_size;
    int blob_size = (bits == 4) ? ((block_size + 1) / 2) : block_size;
    size_t need_q = (size_t)N * (size_t)n_blocks * (size_t)blob_size;
    size_t need_s = (size_t)N * (size_t)n_blocks;
    if (B_quant->size < need_q || scales->size < need_s) return;
    int has_bias = (bias != NULL && bias->data != NULL && bias->size >= (size_t)N);

    const uint8_t* q_base = (const uint8_t*)B_quant->data;

    if (A->dtype == DTYPE_FLOAT32 && Y->dtype == DTYPE_FLOAT32) {
        const float* a_ptr = (const float*)A->data;
        float* y_ptr = (float*)Y->data;
        const float* s_f32 = (scales->dtype == DTYPE_FLOAT32) ? (const float*)scales->data : NULL;
        const float* b_f32 = (has_bias && bias->dtype == DTYPE_FLOAT32) ? (const float*)bias->data : NULL;

        size_t work = M * (size_t)N * (size_t)K;
        #pragma omp parallel for collapse(2) if(work >= 32768)
        for (size_t m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                const float* a_row = a_ptr + m * (size_t)K;
                const uint8_t* q_n = q_base + (size_t)n * (size_t)n_blocks * (size_t)blob_size;
                double total = has_bias ? (b_f32 ? (double)b_f32[n] : get_value_as_double(bias, (size_t)n)) : 0.0;

                for (int blk = 0; blk < n_blocks; ++blk) {
                    int k0 = blk * block_size;
                    int vk = (k0 + block_size <= K) ? block_size : (K - k0);
                    const uint8_t* q_blk = q_n + (size_t)blk * (size_t)blob_size;
                    size_t s_idx = (size_t)n * (size_t)n_blocks + (size_t)blk;
                    double sc = s_f32 ? (double)s_f32[s_idx] : get_value_as_double(scales, s_idx);
                    double zp = (double)nbits_read_zp(zero_points, N, n_blocks, bits, n, blk);
                    double aq = (bits == 4)
                        ? nbits_dot_b4_f32(a_row + k0, q_blk, zp, vk)
                        : nbits_dot_b8_f32(a_row + k0, q_blk, zp, vk);
                    total += sc * aq;
                }
                y_ptr[m * (size_t)N + (size_t)n] = (float)total;
            }
        }
        return;
    }

    size_t work = M * (size_t)N * (size_t)K;
    #pragma omp parallel for collapse(2) if(work >= 32768)
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const uint8_t* q_n = q_base + (size_t)n * (size_t)n_blocks * (size_t)blob_size;
            double total = has_bias ? get_value_as_double(bias, (size_t)n) : 0.0;
            size_t a_base = m * (size_t)K;
            for (int blk = 0; blk < n_blocks; ++blk) {
                int k0 = blk * block_size;
                int vk = (k0 + block_size <= K) ? block_size : (K - k0);
                const uint8_t* q_blk = q_n + (size_t)blk * (size_t)blob_size;
                double sc = get_value_as_double(scales, (size_t)n * (size_t)n_blocks + (size_t)blk);
                double zp = (double)nbits_read_zp(zero_points, N, n_blocks, bits, n, blk);
                double blk_acc = 0.0;
                if (bits == 4) {
                    for (int j = 0; j < vk; ++j) {
                        uint8_t bv = q_blk[j >> 1];
                        int qv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
                        blk_acc += get_value_as_double(A, a_base + (size_t)(k0 + j)) * ((double)qv - zp);
                    }
                } else {
                    for (int j = 0; j < vk; ++j) {
                        blk_acc += get_value_as_double(A, a_base + (size_t)(k0 + j)) * ((double)q_blk[j] - zp);
                    }
                }
                total += sc * blk_acc;
            }
            set_tensor_value_from_float(Y, m * (size_t)N + (size_t)n, total);
        }
    }
}

TENSOR_TARGET_CLONES static void geglu_f32_same_shape(const float* g, const float* u, float* y, size_t n, int approx) {
    if (approx == 1) {
        #pragma omp parallel for if(n >= 32768)
        for (size_t i = 0; i < n; ++i) {
            y[i] = fast_geluf_tanh_ieee(g[i]) * u[i];
        }
    } else {
        #pragma omp parallel for if(n >= 32768)
        for (size_t i = 0; i < n; ++i) {
            y[i] = fast_geluf_exact_ieee(g[i]) * u[i];
        }
    }
}

void geglu_forward(const Tensor* gate, const Tensor* up, Tensor* Y, int approximate) {
    if (!gate || !up || !Y || !gate->data || !up->data || !Y->data) return;
    if (Y->size == 0) return;

    int same_shape = (gate->ndim == up->ndim && gate->ndim == Y->ndim && gate->size == Y->size && up->size == Y->size);
    if (same_shape) {
        for (int d = 0; d < Y->ndim; ++d) {
            if (gate->shape[d] != Y->shape[d] || up->shape[d] != Y->shape[d]) {
                same_shape = 0;
                break;
            }
        }
    }

    if (same_shape && gate->dtype == DTYPE_FLOAT32 && up->dtype == DTYPE_FLOAT32 && Y->dtype == DTYPE_FLOAT32) {
        geglu_f32_same_shape((const float*)gate->data, (const float*)up->data, (float*)Y->data, Y->size, approximate);
        return;
    }

    int out_ndim = Y->ndim;
    size_t g_strides[MAX_NDIM] = {0};
    size_t u_strides[MAX_NDIM] = {0};
    size_t y_strides[MAX_NDIM] = {0};
    if (out_ndim > 0) {
        y_strides[out_ndim - 1] = 1;
        for (int d = out_ndim - 2; d >= 0; --d) y_strides[d] = y_strides[d + 1] * (size_t)Y->shape[d + 1];
        size_t gs = 1, us = 1;
        for (int d = out_ndim - 1; d >= 0; --d) {
            int gd_idx = d - (out_ndim - gate->ndim);
            int ud_idx = d - (out_ndim - up->ndim);
            int g_dim = (gd_idx >= 0) ? gate->shape[gd_idx] : 1;
            int u_dim = (ud_idx >= 0) ? up->shape[ud_idx] : 1;
            g_strides[d] = (g_dim == 1) ? 0 : gs;
            u_strides[d] = (u_dim == 1) ? 0 : us;
            if (gd_idx >= 0) gs *= (size_t)g_dim;
            if (ud_idx >= 0) us *= (size_t)u_dim;
        }
    }

    #pragma omp parallel for if(Y->size >= 32768)
    for (size_t i = 0; i < Y->size; ++i) {
        size_t gi = 0, ui = 0;
        if (same_shape) {
            gi = i;
            ui = i;
        } else if (out_ndim > 0) {
            size_t rem = i;
            for (int d = 0; d < out_ndim; ++d) {
                size_t c = rem / y_strides[d];
                rem %= y_strides[d];
                gi += c * g_strides[d];
                ui += c * u_strides[d];
            }
        }
        double gv = get_value_as_double(gate, gi);
        double uv = get_value_as_double(up, ui);
        double gelu_v;
        if (approximate == 1) {
            double inner = 0.7978845608028654 * (gv + 0.044715 * gv * gv * gv);
            gelu_v = 0.5 * gv * (1.0 + tanh(inner));
        } else {
            gelu_v = 0.5 * gv * (1.0 + erf(gv * M_SQRT1_2));
        }
        set_tensor_value_from_float(Y, i, gelu_v * uv);
    }
}
