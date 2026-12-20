#ifndef TENSOR_OPS_INTERNAL_H
#define TENSOR_OPS_INTERNAL_H

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"
#endif

#include "tensor_ops.h"
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <omp.h>
#include <float.h>

#define MAX_NDIM 16

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && !defined(__SANITIZE_ADDRESS__) && defined(TENSOR_OPS_ENABLE_TARGET_CLONES)
#define TENSOR_TARGET_CLONES __attribute__((target_clones("arch=x86-64-v4", "arch=x86-64-v3", "default")))
#else
#define TENSOR_TARGET_CLONES
#endif

#if defined(__GNUC__)
#define TENSOR_ALWAYS_INLINE static inline __attribute__((always_inline))
#else
#define TENSOR_ALWAYS_INLINE static inline
#endif

TENSOR_ALWAYS_INLINE float fast_expf_neg_finite(float x) {
    float xc = x < -103.97208f ? -103.97208f : (x > 0.0f ? 0.0f : x);
    const float magic = 12582912.0f;
    float zb = xc * 1.4426950408889634f + magic;
    float z = zb - magic;
    uint32_t zb_bits = 0;
    memcpy(&zb_bits, &zb, sizeof(uint32_t));
    int32_t n = (int32_t)zb_bits - 0x4B400000;
    float r = (xc - z * 0.693145751953125f) - z * 1.428606765330187e-6f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.001388889f)))));
    int32_t n1 = n >> 1;
    int32_t n2 = n - n1;
    uint32_t u1 = (uint32_t)(n1 + 127) << 23;
    uint32_t u2 = (uint32_t)(n2 + 127) << 23;
    float s1 = 0.0f, s2 = 0.0f;
    memcpy(&s1, &u1, sizeof(float));
    memcpy(&s2, &u2, sizeof(float));
    float res = (p * s1) * s2;
    return x < -103.97208f ? 0.0f : res;
}

void sgemm_nn_tiled_f32(const float* A, const float* B, float* Y, int M, int K, int N, int use_omp);
void dgemm_nn_tiled_f64(const double* A, const double* B, double* Y, int M, int K, int N, int use_omp);
int try_conv2d_f32_fast(const Tensor* X, const Tensor* W, const Tensor* B, Tensor* Y, const ConvParams* params);

#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif

#define PI 3.141592653589793238462643383279502884197

#define TWO_PI (2.0 * PI)

#define HALF_PI (PI / 2.0)

#include "tensor_ops_dtype.h"

static inline float get_value_as_float(const Tensor* tensor, size_t index) {
    switch (tensor->dtype) {
        case DTYPE_FLOAT8_E4M3: return fp8_e4m3_to_float(((uint8_t*)tensor->data)[index]);
        case DTYPE_FLOAT8_E5M2: return fp8_e5m2_to_float(((uint8_t*)tensor->data)[index]);
        case DTYPE_FLOAT8_E4M3FNUZ: return fp8_e4m3fnuz_to_float(((uint8_t*)tensor->data)[index]);
        case DTYPE_FLOAT8_E5M2FNUZ: return fp8_e5m2fnuz_to_float(((uint8_t*)tensor->data)[index]);
        case DTYPE_FLOAT4_E2M1: return fp4_e2m1_to_float(((uint8_t*)tensor->data)[index]);
        case DTYPE_FLOAT8_E8M0: return fp8_e8m0_to_float(((uint8_t*)tensor->data)[index]);
        case DTYPE_FLOAT16: return float16_to_float(((uint16_t*)tensor->data)[index]);
        case DTYPE_BFLOAT16: return bfloat16_to_float(((uint16_t*)tensor->data)[index]);
        case DTYPE_FLOAT32: return ((float*)tensor->data)[index];
        case DTYPE_FLOAT64: return (float)((double*)tensor->data)[index];
        case DTYPE_INT4: {

            int8_t val = ((int8_t*)tensor->data)[index];

            if (val & 0x08) {
                val |= 0xF0;
            } else {
                val &= 0x0F;
            }
            return (float)val;
        }
        case DTYPE_UINT4: return (float)(((uint8_t*)tensor->data)[index] & 0x0F);
        case DTYPE_INT2: return (float)sign_extend_integer_bits(((uint8_t*)tensor->data)[index], 2);
        case DTYPE_UINT2: return (float)(((uint8_t*)tensor->data)[index] & 0x03);
        case DTYPE_INT8: return (float)((int8_t*)tensor->data)[index];
        case DTYPE_UINT8: return (float)((uint8_t*)tensor->data)[index];
        case DTYPE_BOOL: return ((uint8_t*)tensor->data)[index] ? 1.0f : 0.0f;
        case DTYPE_INT16: return (float)((int16_t*)tensor->data)[index];
        case DTYPE_UINT16: return (float)((uint16_t*)tensor->data)[index];
        case DTYPE_INT32: return (float)((int32_t*)tensor->data)[index];
        case DTYPE_UINT32: return (float)((uint32_t*)tensor->data)[index];
        case DTYPE_INT64: return (float)((int64_t*)tensor->data)[index];
        case DTYPE_UINT64: return (float)((uint64_t*)tensor->data)[index];
        default: return 0.0f;
    }
}

static inline double get_value_as_double(const Tensor* tensor, size_t index) {
    switch (tensor->dtype) {
        case DTYPE_FLOAT8_E4M3: return (double)fp8_e4m3_to_float(((uint8_t*)tensor->data)[index]);
        case DTYPE_FLOAT8_E5M2: return (double)fp8_e5m2_to_float(((uint8_t*)tensor->data)[index]);
        case DTYPE_FLOAT8_E4M3FNUZ: return (double)fp8_e4m3fnuz_to_float(((uint8_t*)tensor->data)[index]);
        case DTYPE_FLOAT8_E5M2FNUZ: return (double)fp8_e5m2fnuz_to_float(((uint8_t*)tensor->data)[index]);
        case DTYPE_FLOAT4_E2M1: return (double)fp4_e2m1_to_float(((uint8_t*)tensor->data)[index]);
        case DTYPE_FLOAT8_E8M0: return (double)fp8_e8m0_to_float(((uint8_t*)tensor->data)[index]);
        case DTYPE_FLOAT32: return (double)((float*)tensor->data)[index];
        case DTYPE_FLOAT16: return (double)float16_to_float(((uint16_t*)tensor->data)[index]);
        case DTYPE_BFLOAT16: return (double)bfloat16_to_float(((uint16_t*)tensor->data)[index]);
        case DTYPE_INT4: {

            int8_t val = ((int8_t*)tensor->data)[index];

            if (val & 0x08) {
                val |= 0xF0;
            } else {
                val &= 0x0F;
            }
            return (double)val;
        }
        case DTYPE_UINT4: return (double)(((uint8_t*)tensor->data)[index] & 0x0F);
        case DTYPE_INT2: return (double)sign_extend_integer_bits(((uint8_t*)tensor->data)[index], 2);
        case DTYPE_UINT2: return (double)(((uint8_t*)tensor->data)[index] & 0x03);
        case DTYPE_INT8: return (double)((int8_t*)tensor->data)[index];
        case DTYPE_UINT8: return (double)((uint8_t*)tensor->data)[index];
        case DTYPE_BOOL: return ((uint8_t*)tensor->data)[index] ? 1.0 : 0.0;
        case DTYPE_INT16: return (double)((int16_t*)tensor->data)[index];
        case DTYPE_UINT16: return (double)((uint16_t*)tensor->data)[index];
        case DTYPE_INT32: return (double)((int32_t*)tensor->data)[index];
        case DTYPE_UINT32: return (double)((uint32_t*)tensor->data)[index];
        case DTYPE_INT64: return (double)((int64_t*)tensor->data)[index];
        case DTYPE_UINT64: return (double)((uint64_t*)tensor->data)[index];
        case DTYPE_FLOAT64: return ((double*)tensor->data)[index];
        default: return 0.0;
    }
}

static inline int64_t get_value_as_int64(const Tensor* tensor, size_t index) {
    switch (tensor->dtype) {
        case DTYPE_FLOAT32: return double_to_int64_sat((double)((float*)tensor->data)[index]);
        case DTYPE_FLOAT16: return double_to_int64_sat((double)float16_to_float(((uint16_t*)tensor->data)[index]));
        case DTYPE_BFLOAT16: return double_to_int64_sat((double)bfloat16_to_float(((uint16_t*)tensor->data)[index]));
        case DTYPE_FLOAT8_E4M3: return double_to_int64_sat((double)fp8_e4m3_to_float(((uint8_t*)tensor->data)[index]));
        case DTYPE_FLOAT8_E5M2: return double_to_int64_sat((double)fp8_e5m2_to_float(((uint8_t*)tensor->data)[index]));
        case DTYPE_FLOAT8_E4M3FNUZ: return double_to_int64_sat((double)fp8_e4m3fnuz_to_float(((uint8_t*)tensor->data)[index]));
        case DTYPE_FLOAT8_E5M2FNUZ: return double_to_int64_sat((double)fp8_e5m2fnuz_to_float(((uint8_t*)tensor->data)[index]));
        case DTYPE_FLOAT4_E2M1: return double_to_int64_sat((double)fp4_e2m1_to_float(((uint8_t*)tensor->data)[index]));
        case DTYPE_FLOAT8_E8M0: return double_to_int64_sat((double)fp8_e8m0_to_float(((uint8_t*)tensor->data)[index]));
        case DTYPE_INT4: {

            int8_t val = ((int8_t*)tensor->data)[index];

            if (val & 0x08) {
                val |= 0xF0;
            } else {
                val &= 0x0F;
            }
            return (int64_t)val;
        }
        case DTYPE_UINT4: return (int64_t)(((uint8_t*)tensor->data)[index] & 0x0F);
        case DTYPE_INT2: return sign_extend_integer_bits(((uint8_t*)tensor->data)[index], 2);
        case DTYPE_UINT2: return (int64_t)(((uint8_t*)tensor->data)[index] & 0x03);
        case DTYPE_INT8: return (int64_t)((int8_t*)tensor->data)[index];
        case DTYPE_UINT8: return (int64_t)((uint8_t*)tensor->data)[index];
        case DTYPE_BOOL: return ((uint8_t*)tensor->data)[index] ? 1 : 0;
        case DTYPE_INT16: return (int64_t)((int16_t*)tensor->data)[index];
        case DTYPE_UINT16: return (int64_t)((uint16_t*)tensor->data)[index];
        case DTYPE_INT32: return (int64_t)((int32_t*)tensor->data)[index];
        case DTYPE_UINT32: return (int64_t)((uint32_t*)tensor->data)[index];
        case DTYPE_INT64: return ((int64_t*)tensor->data)[index];
        case DTYPE_UINT64: {
            uint64_t value = ((uint64_t*)tensor->data)[index];
            return value > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)value;
        }
        case DTYPE_FLOAT64: return double_to_int64_sat(((double*)tensor->data)[index]);
        default: return 0;
    }
}

static inline uint64_t get_integer_value_as_uint64(const Tensor* tensor, size_t index) {
    switch (tensor->dtype) {
        case DTYPE_INT4: {
            int8_t val = ((int8_t*)tensor->data)[index];
            if (val & 0x08) {
                val |= 0xF0;
            } else {
                val &= 0x0F;
            }
            return (uint64_t)(int64_t)val;
        }
        case DTYPE_UINT4: return (uint64_t)(((uint8_t*)tensor->data)[index] & 0x0F);
        case DTYPE_INT2: return (uint64_t)sign_extend_integer_bits(((uint8_t*)tensor->data)[index], 2);
        case DTYPE_UINT2: return (uint64_t)(((uint8_t*)tensor->data)[index] & 0x03);
        case DTYPE_INT8: return (uint64_t)(int64_t)((int8_t*)tensor->data)[index];
        case DTYPE_UINT8: return (uint64_t)((uint8_t*)tensor->data)[index];
        case DTYPE_BOOL: return ((uint8_t*)tensor->data)[index] ? 1ULL : 0ULL;
        case DTYPE_INT16: return (uint64_t)(int64_t)((int16_t*)tensor->data)[index];
        case DTYPE_UINT16: return (uint64_t)((uint16_t*)tensor->data)[index];
        case DTYPE_INT32: return (uint64_t)(int64_t)((int32_t*)tensor->data)[index];
        case DTYPE_UINT32: return (uint64_t)((uint32_t*)tensor->data)[index];
        case DTYPE_INT64: return (uint64_t)((int64_t*)tensor->data)[index];
        case DTYPE_UINT64: return ((uint64_t*)tensor->data)[index];
        default: return wrap_float_to_unsigned_bits(get_value_as_double(tensor, index), 64);
    }
}

typedef enum {
    TENSOR_COMPARE_EQ = 0,
    TENSOR_COMPARE_GT = 1,
    TENSOR_COMPARE_LT = 2,
    TENSOR_COMPARE_GE = 3,
    TENSOR_COMPARE_LE = 4,
} TensorCompareOp;

static inline int compare_integer_values_exact(const Tensor* A, size_t a_index, const Tensor* B, size_t b_index) {
    int a_unsigned = is_unsigned_integer_dtype(A->dtype);
    int b_unsigned = is_unsigned_integer_dtype(B->dtype);

    if (a_unsigned && b_unsigned) {
        uint64_t a = get_integer_value_as_uint64(A, a_index);
        uint64_t b = get_integer_value_as_uint64(B, b_index);
        return (a > b) - (a < b);
    }

    if (!a_unsigned && !b_unsigned) {
        int64_t a = get_value_as_int64(A, a_index);
        int64_t b = get_value_as_int64(B, b_index);
        return (a > b) - (a < b);
    }

    if (a_unsigned) {
        uint64_t a = get_integer_value_as_uint64(A, a_index);
        int64_t b = get_value_as_int64(B, b_index);
        if (b < 0) return 1;
        uint64_t b_u = (uint64_t)b;
        return (a > b_u) - (a < b_u);
    }

    int64_t a = get_value_as_int64(A, a_index);
    uint64_t b = get_integer_value_as_uint64(B, b_index);
    if (a < 0) return -1;
    uint64_t a_u = (uint64_t)a;
    return (a_u > b) - (a_u < b);
}

static inline int compare_tensor_values(const Tensor* A, size_t a_index, const Tensor* B, size_t b_index, TensorCompareOp op) {
    if (is_integer_dtype(A->dtype) && is_integer_dtype(B->dtype)) {
        int cmp = compare_integer_values_exact(A, a_index, B, b_index);
        switch (op) {
            case TENSOR_COMPARE_EQ: return cmp == 0;
            case TENSOR_COMPARE_GT: return cmp > 0;
            case TENSOR_COMPARE_LT: return cmp < 0;
            case TENSOR_COMPARE_GE: return cmp >= 0;
            case TENSOR_COMPARE_LE: return cmp <= 0;
            default: return 0;
        }
    }

    double a = get_value_as_double(A, a_index);
    double b = get_value_as_double(B, b_index);
    switch (op) {
        case TENSOR_COMPARE_EQ: return a == b;
        case TENSOR_COMPARE_GT: return a > b;
        case TENSOR_COMPARE_LT: return a < b;
        case TENSOR_COMPARE_GE: return a >= b;
        case TENSOR_COMPARE_LE: return a <= b;
        default: return 0;
    }
}

static inline void set_integer_value_wrapped(Tensor* tensor, size_t index, uint64_t raw_value) {
    switch (tensor->dtype) {
        case DTYPE_INT4:   ((int8_t*)tensor->data)[index] = (int8_t)sign_extend_integer_bits(raw_value, 4); break;
        case DTYPE_UINT4:  ((uint8_t*)tensor->data)[index] = (uint8_t)(raw_value & 0x0F); break;
        case DTYPE_INT2:   ((int8_t*)tensor->data)[index] = (int8_t)sign_extend_integer_bits(raw_value, 2); break;
        case DTYPE_UINT2:  ((uint8_t*)tensor->data)[index] = (uint8_t)(raw_value & 0x03); break;
        case DTYPE_INT8:   ((int8_t*)tensor->data)[index] = (int8_t)sign_extend_integer_bits(raw_value, 8); break;
        case DTYPE_UINT8:  ((uint8_t*)tensor->data)[index] = (uint8_t)raw_value; break;
        case DTYPE_BOOL:   ((uint8_t*)tensor->data)[index] = raw_value != 0; break;
        case DTYPE_INT16:  ((int16_t*)tensor->data)[index] = (int16_t)sign_extend_integer_bits(raw_value, 16); break;
        case DTYPE_UINT16: ((uint16_t*)tensor->data)[index] = (uint16_t)raw_value; break;
        case DTYPE_INT32:  ((int32_t*)tensor->data)[index] = (int32_t)sign_extend_integer_bits(raw_value, 32); break;
        case DTYPE_UINT32: ((uint32_t*)tensor->data)[index] = (uint32_t)raw_value; break;
        case DTYPE_INT64:  ((int64_t*)tensor->data)[index] = sign_extend_integer_bits(raw_value, 64); break;
        case DTYPE_UINT64: ((uint64_t*)tensor->data)[index] = raw_value; break;
        default: break;
    }
}

static inline void set_tensor_value_from_int(Tensor* tensor, size_t index, int64_t value) {
    switch (tensor->dtype) {
        case DTYPE_INT4:    ((int8_t*)tensor->data)[index] = saturate_cast_int4(value); break;
        case DTYPE_UINT4:   ((uint8_t*)tensor->data)[index] = saturate_cast_uint4(value); break;
        case DTYPE_INT2:    ((int8_t*)tensor->data)[index] = saturate_cast_int2(value); break;
        case DTYPE_UINT2:   ((uint8_t*)tensor->data)[index] = saturate_cast_uint2(value); break;
        case DTYPE_INT8:    ((int8_t*)tensor->data)[index] = saturate_cast_int8(value); break;
        case DTYPE_UINT8: ((uint8_t*)tensor->data)[index] = saturate_cast_uint8(value); break;
        case DTYPE_BOOL:    ((uint8_t*)tensor->data)[index] = value != 0; break;
        case DTYPE_INT16:   ((int16_t*)tensor->data)[index] = saturate_cast_int16(value); break;
        case DTYPE_UINT16:  ((uint16_t*)tensor->data)[index] = saturate_cast_uint16(value); break;
        case DTYPE_INT32:   ((int32_t*)tensor->data)[index] = saturate_cast_int32(value); break;
        case DTYPE_UINT32:  ((uint32_t*)tensor->data)[index] = saturate_cast_uint32(value); break;
        case DTYPE_INT64:   ((int64_t*)tensor->data)[index] = value; break;
        case DTYPE_UINT64:  ((uint64_t*)tensor->data)[index] = saturate_cast_uint64(value); break;

        case DTYPE_FLOAT8_E4M3: ((uint8_t*)tensor->data)[index] = float_to_fp8_e4m3((float)value); break;
        case DTYPE_FLOAT8_E5M2: ((uint8_t*)tensor->data)[index] = float_to_fp8_e5m2((float)value); break;
        case DTYPE_FLOAT8_E4M3FNUZ: ((uint8_t*)tensor->data)[index] = float_to_fp8_e4m3fnuz((float)value); break;
        case DTYPE_FLOAT8_E5M2FNUZ: ((uint8_t*)tensor->data)[index] = float_to_fp8_e5m2fnuz((float)value); break;
        case DTYPE_FLOAT4_E2M1: ((uint8_t*)tensor->data)[index] = float_to_fp4_e2m1((float)value); break;
        case DTYPE_FLOAT8_E8M0: ((uint8_t*)tensor->data)[index] = float_to_fp8_e8m0((float)value); break;
        case DTYPE_FLOAT16:     ((uint16_t*)tensor->data)[index] = float_to_float16((float)value); break;
        case DTYPE_BFLOAT16:    ((uint16_t*)tensor->data)[index] = float_to_bfloat16((float)value); break;
        case DTYPE_FLOAT32: ((float*)tensor->data)[index] = (float)value; break;
        case DTYPE_FLOAT64: ((double*)tensor->data)[index] = (double)value; break;
        default: break;
    }
}

static inline void set_tensor_value_from_float(Tensor* tensor, size_t index, double value) {
    switch (tensor->dtype) {
        case DTYPE_FLOAT8_E4M3: ((uint8_t*)tensor->data)[index] = float_to_fp8_e4m3((float)value); break;
        case DTYPE_FLOAT8_E5M2: ((uint8_t*)tensor->data)[index] = float_to_fp8_e5m2((float)value); break;
        case DTYPE_FLOAT8_E4M3FNUZ: ((uint8_t*)tensor->data)[index] = float_to_fp8_e4m3fnuz((float)value); break;
        case DTYPE_FLOAT8_E5M2FNUZ: ((uint8_t*)tensor->data)[index] = float_to_fp8_e5m2fnuz((float)value); break;
        case DTYPE_FLOAT4_E2M1: ((uint8_t*)tensor->data)[index] = float_to_fp4_e2m1((float)value); break;
        case DTYPE_FLOAT8_E8M0: ((uint8_t*)tensor->data)[index] = float_to_fp8_e8m0((float)value); break;
        case DTYPE_FLOAT16:  ((uint16_t*)tensor->data)[index] = float_to_float16((float)value); break;
        case DTYPE_BFLOAT16: ((uint16_t*)tensor->data)[index] = float_to_bfloat16((float)value); break;
        case DTYPE_FLOAT32: ((float*)tensor->data)[index] = (float)value; break;
        case DTYPE_FLOAT64: ((double*)tensor->data)[index] = value; break;

        case DTYPE_INT4:    ((int8_t*)tensor->data)[index] = saturate_cast_int4(double_to_int64_sat(value)); break;
        case DTYPE_UINT4:   ((uint8_t*)tensor->data)[index] = saturate_cast_uint4(double_to_int64_sat(value)); break;
        case DTYPE_INT2:    ((int8_t*)tensor->data)[index] = saturate_cast_int2(double_to_int64_sat(value)); break;
        case DTYPE_UINT2:   ((uint8_t*)tensor->data)[index] = saturate_cast_uint2(double_to_int64_sat(value)); break;
        case DTYPE_INT8:    ((int8_t*)tensor->data)[index] = saturate_cast_int8(double_to_int64_sat(value)); break;
        case DTYPE_UINT8:   ((uint8_t*)tensor->data)[index] = saturate_cast_uint8(double_to_int64_sat(value)); break;
        case DTYPE_BOOL:    ((uint8_t*)tensor->data)[index] = value != 0.0; break;
        case DTYPE_INT16:   ((int16_t*)tensor->data)[index] = saturate_cast_int16(double_to_int64_sat(value)); break;
        case DTYPE_UINT16:  ((uint16_t*)tensor->data)[index] = saturate_cast_uint16(double_to_int64_sat(value)); break;
        case DTYPE_INT32:   ((int32_t*)tensor->data)[index] = saturate_cast_int32(double_to_int64_sat(value)); break;
        case DTYPE_UINT32:  ((uint32_t*)tensor->data)[index] = saturate_cast_uint32(double_to_int64_sat(value)); break;
        case DTYPE_INT64:   ((int64_t*)tensor->data)[index] = double_to_int64_sat(value); break;
        case DTYPE_UINT64:  ((uint64_t*)tensor->data)[index] = double_to_uint64_sat(value); break;
        default: break;
    }
}

static inline void set_tensor_value_for_cast_options(
    Tensor* tensor, size_t index, const Tensor* input, size_t input_index, int saturate, int round_mode
) {
    if (!tensor || !input || !tensor->data || !input->data) return;

    if (tensor->dtype == DTYPE_BOOL) {
        if (is_integer_dtype(input->dtype)) {
            set_tensor_value_from_int(tensor, index, get_integer_value_as_uint64(input, input_index) != 0ULL);
        } else {
            set_tensor_value_from_int(tensor, index, get_value_as_double(input, input_index) != 0.0);
        }
        return;
    }

    if (!is_integer_dtype(tensor->dtype)) {
        double v = (input->dtype == DTYPE_UINT64)
            ? (double)((uint64_t*)input->data)[input_index]
            : ((input->dtype == DTYPE_INT64) ? (double)((int64_t*)input->data)[input_index] : get_value_as_double(input, input_index));
        switch (tensor->dtype) {
            case DTYPE_FLOAT8_E4M3:
                ((uint8_t*)tensor->data)[index] = float_to_fp8_e4m3_saturate((float)v, saturate);
                return;
            case DTYPE_FLOAT8_E5M2:
                ((uint8_t*)tensor->data)[index] = float_to_fp8_e5m2_saturate((float)v, saturate);
                return;
            case DTYPE_FLOAT8_E4M3FNUZ:
                ((uint8_t*)tensor->data)[index] = float_to_fp8_e4m3fnuz_saturate((float)v, saturate);
                return;
            case DTYPE_FLOAT8_E5M2FNUZ:
                ((uint8_t*)tensor->data)[index] = float_to_fp8_e5m2fnuz_saturate((float)v, saturate);
                return;
            case DTYPE_FLOAT8_E8M0:
                ((uint8_t*)tensor->data)[index] = float_to_fp8_e8m0_options((float)v, saturate, round_mode);
                return;
            default:
                set_tensor_value_from_float(tensor, index, v);
                return;
        }
    }

    int bits = integer_dtype_bits(tensor->dtype);
    if (!is_integer_dtype(input->dtype) && (bits == 2 || bits == 4)) {
        double fv = get_value_as_double(input, input_index);
        if (!isfinite(fv)) {
            set_integer_value_wrapped(tensor, index, 0ULL);
            return;
        }
        double tv = trunc(fv);
        double lo = is_unsigned_integer_dtype(tensor->dtype) ? 0.0 : -(double)(1 << (bits - 1));
        double hi = is_unsigned_integer_dtype(tensor->dtype) ? (double)((1 << bits) - 1) : (double)((1 << (bits - 1)) - 1);
        if (tv < lo || tv > hi) {
            set_integer_value_wrapped(tensor, index, 0ULL);
            return;
        }
        set_integer_value_wrapped(tensor, index, (uint64_t)(int64_t)tv);
        return;
    }
    uint64_t raw_value = is_integer_dtype(input->dtype)
        ? get_integer_value_as_uint64(input, input_index)
        : wrap_float_to_unsigned_bits(get_value_as_double(input, input_index), bits);

    set_integer_value_wrapped(tensor, index, raw_value);
}

static inline void set_tensor_value_for_cast(Tensor* tensor, size_t index, const Tensor* input, size_t input_index) {
    set_tensor_value_for_cast_options(tensor, index, input, input_index, 1, 0);
}

static inline void copy_tensor_element(Tensor* dst, size_t dst_index, const Tensor* src, size_t src_index) {
    if (!dst || !src || !dst->data || !src->data) return;

    size_t dst_elem_size = get_dtype_size(dst->dtype);
    size_t src_elem_size = get_dtype_size(src->dtype);
    if (dst->dtype == src->dtype && dst_elem_size == src_elem_size) {
        memcpy((uint8_t*)dst->data + dst_index * dst_elem_size,
               (const uint8_t*)src->data + src_index * src_elem_size,
               dst_elem_size);
        return;
    }

    set_tensor_value_from_float(dst, dst_index, get_value_as_double(src, src_index));
}

static inline void apply_scatter_update(Tensor* data, size_t data_index, const Tensor* updates, size_t update_index, int reduction) {
    if (!data || !updates || !data->data || !updates->data) return;

    if (reduction == 0) {
        copy_tensor_element(data, data_index, updates, update_index);
        return;
    }

    if (reduction == 3 || reduction == 4) {
        TensorCompareOp op = reduction == 3 ? TENSOR_COMPARE_GT : TENSOR_COMPARE_LT;
        if (compare_tensor_values(updates, update_index, data, data_index, op)) {
            copy_tensor_element(data, data_index, updates, update_index);
        }
        return;
    }

    if (is_integer_dtype(data->dtype) && is_integer_dtype(updates->dtype)) {
        uint64_t old_value = get_integer_value_as_uint64(data, data_index);
        uint64_t update_value = get_integer_value_as_uint64(updates, update_index);
        uint64_t result = reduction == 1 ? old_value + update_value : old_value * update_value;
        set_integer_value_wrapped(data, data_index, result);
        return;
    }

    double old_value = get_value_as_double(data, data_index);
    double update_value = get_value_as_double(updates, update_index);
    double result = reduction == 1 ? old_value + update_value : old_value * update_value;
    set_tensor_value_from_float(data, data_index, result);
}

#define IS_INT_TYPE(d) is_integer_dtype(d)

#ifndef UNARY_OP_IMPL

#define TENSOR_OMP_THRESHOLD 32768

#define UNARY_OP_IMPL(FUNC_NAME, MATH_LOGIC) \
void FUNC_NAME(const Tensor* input, Tensor* output) { \
    if (!input || !output || !input->data || !output->data || input->size != output->size) return; \
    size_t n = input->size; \
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) { \
        const float* __restrict in_p = (const float*)input->data; \
        float* __restrict out_p = (float*)output->data; \
        _Pragma("omp parallel for if(n >= TENSOR_OMP_THRESHOLD)") \
        for (size_t i = 0; i < n; i++) { \
            double val = (double)in_p[i]; \
            double res = MATH_LOGIC; \
            out_p[i] = (float)res; \
        } \
        return; \
    } \
    if (input->dtype == DTYPE_FLOAT64 && output->dtype == DTYPE_FLOAT64) { \
        const double* __restrict in_p = (const double*)input->data; \
        double* __restrict out_p = (double*)output->data; \
        _Pragma("omp parallel for if(n >= TENSOR_OMP_THRESHOLD)") \
        for (size_t i = 0; i < n; i++) { \
            double val = in_p[i]; \
            double res = MATH_LOGIC; \
            out_p[i] = res; \
        } \
        return; \
    } \
    _Pragma("omp parallel for if(n >= TENSOR_OMP_THRESHOLD)") \
    for (size_t i = 0; i < n; i++) { \
        double val = get_value_as_double(input, i); \
        double res = MATH_LOGIC; \
        set_tensor_value_from_float(output, i, res); \
    } \
}
#endif

#define BINARY_OP_INT_LOGIC(OP_FUNC) \
    switch (O->dtype) { \
        case DTYPE_INT32: { \
            _Pragma("omp parallel for if(O->size >= TENSOR_OMP_THRESHOLD)") \
            for (size_t i = 0; i < O->size; i++) { \
                int64_t val_a = get_value_as_int64(A, i); \
                int64_t val_b = get_value_as_int64(B, i); \
                int64_t res = OP_FUNC(val_a, val_b); \
                set_integer_value_wrapped(O, i, (uint64_t)res); \
            } \
            break; \
        } \
        case DTYPE_INT16: { \
            _Pragma("omp parallel for if(O->size >= TENSOR_OMP_THRESHOLD)") \
            for (size_t i = 0; i < O->size; i++) { \
                int64_t val_a = get_value_as_int64(A, i); \
                int64_t val_b = get_value_as_int64(B, i); \
                int64_t res = OP_FUNC(val_a, val_b); \
                set_integer_value_wrapped(O, i, (uint64_t)res); \
            } \
            break; \
        } \
        case DTYPE_INT8: { \
            _Pragma("omp parallel for if(O->size >= TENSOR_OMP_THRESHOLD)") \
            for (size_t i = 0; i < O->size; i++) { \
                int64_t val_a = get_value_as_int64(A, i); \
                int64_t val_b = get_value_as_int64(B, i); \
                int64_t res = OP_FUNC(val_a, val_b); \
                set_integer_value_wrapped(O, i, (uint64_t)res); \
            } \
            break; \
        } \
        case DTYPE_UINT2: \
        case DTYPE_UINT4: \
        case DTYPE_UINT8: \
        case DTYPE_UINT16: { \
            _Pragma("omp parallel for if(O->size >= TENSOR_OMP_THRESHOLD)") \
            for (size_t i = 0; i < O->size; i++) { \
                uint64_t val_a = get_integer_value_as_uint64(A, i); \
                uint64_t val_b = get_integer_value_as_uint64(B, i); \
                uint64_t res = OP_FUNC##_u(val_a, val_b); \
                set_integer_value_wrapped(O, i, res); \
            } \
            break; \
        } \
        case DTYPE_UINT32: \
        case DTYPE_UINT64: { \
            _Pragma("omp parallel for if(O->size >= TENSOR_OMP_THRESHOLD)") \
            for (size_t i = 0; i < O->size; i++) { \
                uint64_t val_a = get_integer_value_as_uint64(A, i); \
                uint64_t val_b = get_integer_value_as_uint64(B, i); \
                uint64_t res = OP_FUNC##_u(val_a, val_b); \
                set_integer_value_wrapped(O, i, res); \
            } \
            break; \
        } \
        case DTYPE_INT2: \
        case DTYPE_INT4: { \
            _Pragma("omp parallel for if(O->size >= TENSOR_OMP_THRESHOLD)") \
            for (size_t i = 0; i < O->size; i++) { \
                int64_t val_a = get_value_as_int64(A, i); \
                int64_t val_b = get_value_as_int64(B, i); \
                int64_t res = OP_FUNC(val_a, val_b); \
                set_integer_value_wrapped(O, i, (uint64_t)res); \
            } \
            break; \
        } \
        case DTYPE_INT64: { \
            _Pragma("omp parallel for if(O->size >= TENSOR_OMP_THRESHOLD)") \
            for (size_t i = 0; i < O->size; i++) { \
                int64_t val_a = get_value_as_int64(A, i); \
                int64_t val_b = get_value_as_int64(B, i); \
                int64_t res = OP_FUNC(val_a, val_b); \
                set_integer_value_wrapped(O, i, (uint64_t)res); \
            } \
            break; \
        } \
        default: break; \
    }

static inline int64_t op_add(int64_t a, int64_t b) { return sign_extend_integer_bits((uint64_t)a + (uint64_t)b, 64); }

static inline uint64_t op_add_u(uint64_t a, uint64_t b) { return a + b; }

static inline int64_t op_sub(int64_t a, int64_t b) { return sign_extend_integer_bits((uint64_t)a - (uint64_t)b, 64); }

static inline uint64_t op_sub_u(uint64_t a, uint64_t b) { return a - b; }

static inline int64_t op_mul(int64_t a, int64_t b) { return sign_extend_integer_bits((uint64_t)a * (uint64_t)b, 64); }

static inline uint64_t op_mul_u(uint64_t a, uint64_t b) { return a * b; }

static inline int64_t op_div(int64_t a, int64_t b) {
    if (b == 0) return a >= 0 ? INT64_MAX : INT64_MIN;
    if (a == INT64_MIN && b == -1) return INT64_MIN;
    return a / b;
}

static inline uint64_t op_div_u(uint64_t a, uint64_t b) { return b == 0 ? UINT64_MAX : a / b; }

static inline void get_coords_from_index(size_t index, int* coords, int* shape, int ndim) {
    for (int i = ndim - 1; i >= 0; i--) {
        coords[i] = index % shape[i];
        index /= shape[i];
    }
}

static inline size_t get_index_from_coords(int* coords, int* shape, int ndim) {
    size_t index = 0;
    size_t stride = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        index += coords[i] * stride;
        stride *= shape[i];
    }
    return index;
}

static inline int64_t op_max(int64_t a, int64_t b) { return a > b ? a : b; }

static inline uint64_t op_max_u(uint64_t a, uint64_t b) { return a > b ? a : b; }

static inline int64_t op_min(int64_t a, int64_t b) { return a < b ? a : b; }

static inline uint64_t op_min_u(uint64_t a, uint64_t b) { return a < b ? a : b; }

#define BINARY_COMP_IMPL(FUNC_NAME, COMPARE_OP) \
void FUNC_NAME(const Tensor* A, const Tensor* B, Tensor* O) { \
    if (!A || !B || !O) return; \
    size_t loop_size = O->size; \
    _Pragma("omp parallel for if(loop_size >= TENSOR_OMP_THRESHOLD)") \
    for (size_t i = 0; i < loop_size; i++) { \
          \
        uint8_t res = compare_tensor_values(A, i, B, i, COMPARE_OP) ? 1 : 0; \
        set_tensor_value_from_int(O, i, res); \
    } \
}

#define BINARY_LOGIC_IMPL(FUNC_NAME, OP_LOGIC) \
void FUNC_NAME(const Tensor* A, const Tensor* B, Tensor* O) { \
    if (!A || !B || !O) return; \
    _Pragma("omp parallel for if(O->size >= TENSOR_OMP_THRESHOLD)") \
    for (size_t i = 0; i < O->size; i++) { \
        double val_a = get_value_as_double(A, i); \
        double val_b = get_value_as_double(B, i); \
        int bool_a = (val_a != 0); \
        int bool_b = (val_b != 0); \
        uint8_t res = (OP_LOGIC) ? 1 : 0; \
        set_tensor_value_from_int(O, i, res); \
    } \
}

static inline int is_axis_reduced(int axis, int* axes, int num_axes) {
    for (int i = 0; i < num_axes; i++) {
        if (axes[i] == axis) return 1;
    }
    return 0;
}

static inline void prepare_reduce_coords(
    size_t out_index,
    const Tensor* input,
    const Tensor* output,
    const ReduceParams* params,
    int* coords
) {
    int out_coords[MAX_NDIM];
    get_coords_from_index(out_index, out_coords, output->shape, output->ndim);

    if (params->keepdims) {
        for (int d = 0; d < input->ndim; d++) {
            coords[d] = is_axis_reduced(d, params->axes, params->num_axes) ? 0 : out_coords[d];
        }
        return;
    }

    int out_dim_idx = 0;
    for (int d = 0; d < input->ndim; d++) {
        if (is_axis_reduced(d, params->axes, params->num_axes)) {
            coords[d] = 0;
        } else {
            coords[d] = out_coords[out_dim_idx++];
        }
    }
}

static inline size_t reduce_total_steps_for(const Tensor* input, const ReduceParams* params) {
    size_t reduce_total_steps = 1;
    for (int i = 0; i < params->num_axes; i++) {
        reduce_total_steps *= input->shape[params->axes[i]];
    }
    return reduce_total_steps;
}

static inline void update_reduce_coords(const Tensor* input, const ReduceParams* params, int* coords, size_t reduce_index) {
    size_t temp_r = reduce_index;
    for (int k = params->num_axes - 1; k >= 0; k--) {
        int axis_idx = params->axes[k];
        int dim_size = input->shape[axis_idx];
        coords[axis_idx] = temp_r % dim_size;
        temp_r /= dim_size;
    }
}

#define REDUCE_OP_IMPL(FUNC_NAME, INIT_VAL, REDUCE_LOGIC, POST_PROC) \
void FUNC_NAME(const Tensor* input, Tensor* output, ReduceParams* params) { \
    if (!input || !output || !params || !input->data || !output->data) return; \
    int ndim = input->ndim; \
    if (ndim < 0 || ndim > MAX_NDIM || output->ndim < 0 || output->ndim > MAX_NDIM) return; \
    int* axes = params->axes; \
    int num_axes = params->num_axes; \
    if (num_axes < 0 || (num_axes > 0 && !axes)) return; \
    \
      \
    size_t reduce_total_steps = 1; \
    for (int i = 0; i < num_axes; i++) { \
        if (axes[i] < 0 || axes[i] >= ndim) return; \
        reduce_total_steps *= (size_t)input->shape[axes[i]]; \
    } \
    \
    _Pragma("omp parallel for if(output->size * reduce_total_steps >= TENSOR_OMP_THRESHOLD)") \
    for (size_t i = 0; i < output->size; i++) { \
        int coords[MAX_NDIM];   \
        int out_coords[MAX_NDIM];   \
        \
          \
        get_coords_from_index(i, out_coords, output->shape, output->ndim); \
        \
          \
        if (params->keepdims) { \
            for (int d = 0; d < ndim; d++) { \
                coords[d] = is_axis_reduced(d, axes, num_axes) ? 0 : out_coords[d]; \
            } \
        } else { \
            int out_dim_idx = 0; \
            for (int d = 0; d < ndim; d++) { \
                if (is_axis_reduced(d, axes, num_axes)) { \
                    coords[d] = 0;   \
                } else { \
                    coords[d] = out_coords[out_dim_idx++]; \
                } \
            } \
        } \
        \
          \
        double acc = INIT_VAL; \
        \
          \
        for (size_t r = 0; r < reduce_total_steps; r++) { \
              \
            size_t temp_r = r; \
            for (int k = num_axes - 1; k >= 0; k--) { \
                int axis_idx = axes[k]; \
                int dim_size = input->shape[axis_idx]; \
                coords[axis_idx] = temp_r % dim_size; \
                temp_r /= dim_size; \
            } \
            \
              \
            size_t in_idx = get_index_from_coords(coords, input->shape, ndim); \
            double val = get_value_as_double(input, in_idx); \
            REDUCE_LOGIC; \
        } \
        \
          \
        POST_PROC; \
        set_tensor_value_from_float(output, i, acc); \
    } \
}

#define ARG_OP_IMPL(FUNC_NAME, INIT_VAL, CMP_OP, COMPARE_OP) \
void FUNC_NAME(const Tensor* input, Tensor* output, int axis, int select_last_index) { \
    if (!input || !output || !input->data || !output->data) return; \
    int ndim = input->ndim; \
    if (ndim <= 0 || ndim > MAX_NDIM) return; \
    if (axis < 0) axis += ndim; \
    if (axis < 0 || axis >= ndim) return; \
    int axis_dim = input->shape[axis]; \
    if (axis_dim <= 0) return; \
    int keepdims = (output->ndim == input->ndim); \
    \
    _Pragma("omp parallel for if(output->size * (size_t)axis_dim >= TENSOR_OMP_THRESHOLD)") \
    for (size_t i = 0; i < output->size; i++) { \
        int coords[MAX_NDIM]; \
        int out_coords[MAX_NDIM]; \
        get_coords_from_index(i, out_coords, output->shape, output->ndim); \
        \
          \
        int out_ptr = 0; \
        for (int d = 0; d < ndim; d++) { \
            if (d == axis) coords[d] = 0; \
            else { \
                coords[d] = out_coords[out_ptr]; \
                out_ptr++; \
            } \
            if (keepdims && d == axis) out_ptr++; \
        } \
        \
          \
        int64_t best_idx = 0; \
        if (is_integer_dtype(input->dtype)) { \
            coords[axis] = 0; \
            size_t best_input_idx = get_index_from_coords(coords, input->shape, ndim); \
            for (int k = 1; k < axis_dim; k++) { \
                coords[axis] = k; \
                size_t in_idx = get_index_from_coords(coords, input->shape, ndim); \
                int better = compare_tensor_values(input, in_idx, input, best_input_idx, COMPARE_OP); \
                int equal = compare_tensor_values(input, in_idx, input, best_input_idx, TENSOR_COMPARE_EQ); \
                if (better || (select_last_index && equal)) { \
                    best_input_idx = in_idx; \
                    best_idx = k; \
                } \
            } \
        } else { \
            coords[axis] = 0; \
            double best_val = get_value_as_double(input, get_index_from_coords(coords, input->shape, ndim)); \
            best_idx = 0; \
            for (int k = 1; k < axis_dim; k++) { \
                coords[axis] = k; \
                size_t in_idx = get_index_from_coords(coords, input->shape, ndim); \
                double val = get_value_as_double(input, in_idx); \
                int update = 0; \
                if (isnan(val)) { \
                    if (!isnan(best_val) || select_last_index) update = 1; \
                } else if (!isnan(best_val)) { \
                    if (select_last_index) { \
                        if (val CMP_OP best_val || val == best_val) update = 1; \
                    } else { \
                        if (val CMP_OP best_val) update = 1; \
                    } \
                } \
                if (update) { \
                    best_val = val; \
                    best_idx = k; \
                } \
            } \
        } \
        set_tensor_value_from_int(output, i, best_idx); \
    } \
}

#define OMP_ATOMIC_DISPATCH(DTYPE_ENUM, C_TYPE, OP) \
    case DTYPE_ENUM: { \
        C_TYPE* ptr = (C_TYPE*)data->data; \
        C_TYPE v = (C_TYPE)val; \
        _Pragma("omp atomic") \
        ptr[data_idx] OP v; \
        break; \
    }

#define UNARY_OP_WITH_ALPHA_IMPL(FUNC_NAME, MATH_LOGIC) \
void FUNC_NAME(const Tensor* input, Tensor* output, float alpha) { \
    if (!input || !output) return; \
    double a = (double)alpha; \
    _Pragma("omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)") \
    for (size_t i = 0; i < input->size; i++) { \
        double val = get_value_as_double(input, i); \
        double res = MATH_LOGIC; \
        set_tensor_value_from_float(output, i, res); \
    } \
}

static inline int64_t op_bitwise_and(int64_t a, int64_t b) { return sign_extend_integer_bits((uint64_t)a & (uint64_t)b, 64); }

static inline uint64_t op_bitwise_and_u(uint64_t a, uint64_t b) { return a & b; }

static inline int64_t op_bitwise_or(int64_t a, int64_t b) { return sign_extend_integer_bits((uint64_t)a | (uint64_t)b, 64); }

static inline uint64_t op_bitwise_or_u(uint64_t a, uint64_t b) { return a | b; }

static inline int64_t op_bitwise_xor(int64_t a, int64_t b) { return sign_extend_integer_bits((uint64_t)a ^ (uint64_t)b, 64); }

static inline uint64_t op_bitwise_xor_u(uint64_t a, uint64_t b) { return a ^ b; }

static inline int64_t op_shift_left(int64_t a, int64_t b) { return b < 0 || b >= 64 ? 0 : sign_extend_integer_bits((uint64_t)a << (uint64_t)b, 64); }

static inline uint64_t op_shift_left_u(uint64_t a, uint64_t b) { return b >= 64 ? 0 : (a << b); }

static inline int64_t op_shift_right(int64_t a, int64_t b) { return b < 0 || b >= 64 ? 0 : a >> b; }

static inline uint64_t op_shift_right_u(uint64_t a, uint64_t b) { return b >= 64 ? 0 : (a >> b); }

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#endif
