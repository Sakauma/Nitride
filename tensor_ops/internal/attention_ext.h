#ifndef TENSOR_OPS_INTERNAL_ATTENTION_EXT_H
#define TENSOR_OPS_INTERNAL_ATTENTION_EXT_H

#include "../tensor_ops_internal.h"

TENSOR_ALWAYS_INLINE float fast_tanhf_finite(float x) {
    float ax = fabsf(x);
    float e2 = fast_expf_neg_finite(-2.0f * ax);
    float t = (1.0f - e2) / (1.0f + e2);
    return copysignf(t, x);
}

static inline double attn_round_to_dtype(double val, int dtype) {
    if (dtype < 0 || dtype == (int)DTYPE_FLOAT64) return val;
    if (dtype == (int)DTYPE_FLOAT32) return (double)(float)val;
    if (dtype == (int)DTYPE_FLOAT16) return (double)float16_to_float(float_to_float16((float)val));
    if (dtype == (int)DTYPE_BFLOAT16) return (double)bfloat16_to_float(float_to_bfloat16((float)val));
    if (dtype == (int)DTYPE_FLOAT8_E4M3) return (double)fp8_e4m3_to_float(float_to_fp8_e4m3((float)val));
    if (dtype == (int)DTYPE_FLOAT8_E5M2) return (double)fp8_e5m2_to_float(float_to_fp8_e5m2((float)val));
    if (dtype == (int)DTYPE_FLOAT8_E4M3FNUZ) return (double)fp8_e4m3fnuz_to_float(float_to_fp8_e4m3fnuz((float)val));
    if (dtype == (int)DTYPE_FLOAT8_E5M2FNUZ) return (double)fp8_e5m2fnuz_to_float(float_to_fp8_e5m2fnuz((float)val));
    return val;
}

static inline size_t attn_kv_src_offset(
    int input_rank, int batch, int kv_head, int local_seq,
    int kv_heads, int kv_seq, int dim_size
) {
    if (input_rank == 4) {
        return (((size_t)batch * (size_t)kv_heads + (size_t)kv_head) * (size_t)kv_seq + (size_t)local_seq)
             * (size_t)dim_size;
    }
    return (((size_t)batch * (size_t)kv_seq + (size_t)local_seq) * (size_t)kv_heads + (size_t)kv_head)
         * (size_t)dim_size;
}

static inline double attn_ext_mask_value(
    const Tensor* mask, int batch, int q_head, int query, int key, int total_seq
) {
    if (!mask || !mask->data || mask->ndim <= 0 || mask->ndim > 4) return 0.0;
    int m_ndim = mask->ndim;
    int last_size = mask->shape[m_ndim - 1];
    if (last_size <= 0) return -INFINITY;
    int key_coord = 0;
    if (last_size < total_seq) {
        if (key >= last_size) return -INFINITY;
        key_coord = key;
    } else if (last_size == 1) {
        key_coord = 0;
    } else {
        if (key < 0 || key >= last_size) return -INFINITY;
        key_coord = key;
    }

    int target[3] = {batch, q_head, query};
    int offset = 4 - m_ndim;
    size_t flat = (size_t)key_coord;
    size_t stride = (size_t)last_size;
    for (int dim = m_ndim - 2; dim >= 0; --dim) {
        int sz = mask->shape[dim];
        if (sz <= 0) return -INFINITY;
        int coord = (sz == 1) ? 0 : target[dim + offset];
        if (coord < 0 || coord >= sz) return -INFINITY;
        flat += (size_t)coord * stride;
        stride *= (size_t)sz;
    }
    if (mask->dtype == DTYPE_BOOL) {
        return get_value_as_double(mask, flat) == 0.0 ? -INFINITY : 0.0;
    }
    return get_value_as_double(mask, flat);
}

#endif
