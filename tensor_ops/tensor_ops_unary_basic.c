#include "internal/fast_math.h"

#define UNARY_F32_VEC_CASE(CASE_ID, EXPR) \
    case CASE_ID: \
        _Pragma("omp parallel for if(n >= TENSOR_OMP_THRESHOLD)") \
        for (size_t i = 0; i < n; ++i) { \
            float v = in_p[i]; \
            out_p[i] = (EXPR); \
        } \
        break

TENSOR_TARGET_CLONES
static void unary_f32_fast(const float* __restrict in_p, float* __restrict out_p, size_t n, int op) {
    switch (op) {
        UNARY_F32_VEC_CASE(0, isnan(v) ? NAN : (v > 0.0f ? v : 0.0f));
        UNARY_F32_VEC_CASE(1, fast_expf_ieee(v));
        UNARY_F32_VEC_CASE(2, fast_sigmoidf_ieee(v));
        UNARY_F32_VEC_CASE(3, fast_tanhf_ieee(v));
        UNARY_F32_VEC_CASE(4, fabsf(v));
        UNARY_F32_VEC_CASE(5, 1.0f / v);
        UNARY_F32_VEC_CASE(6, sqrtf(v));
        UNARY_F32_VEC_CASE(7, ceilf(v));
        default:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) {
                out_p[i] = floorf(in_p[i]);
            }
            break;
    }
}

void relu_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    size_t n = input->size;
    if (n == 0) return;

    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        unary_f32_fast((const float*)input->data, (float*)output->data, n, 0);
        return;
    }

    if (is_unsigned_integer_dtype(input->dtype)) {
        if (input->dtype == output->dtype) {
            memcpy(output->data, input->data, n * get_dtype_size(input->dtype));
            return;
        }
        #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
        for (size_t i = 0; i < n; i++) {
            uint64_t val = get_integer_value_as_uint64(input, i);
            if (is_integer_dtype(output->dtype)) set_integer_value_wrapped(output, i, val);
            else set_tensor_value_from_float(output, i, (double)val);
        }
        return;
    }

    #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n; i++) {
        if (IS_INT_TYPE(input->dtype)) {
            int64_t val = get_value_as_int64(input, i);
            set_tensor_value_from_int(output, i, val > 0 ? val : 0);
        } else {
            double val = get_value_as_double(input, i);
            set_tensor_value_from_float(output, i, isnan(val) ? NAN : (val > 0.0 ? val : 0.0));
        }
    }
}

void abs_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    size_t n = input->size;
    if (n == 0) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        unary_f32_fast((const float*)input->data, (float*)output->data, n, 4);
        return;
    }
    if (is_unsigned_integer_dtype(input->dtype) && input->dtype == output->dtype) {
        memcpy(output->data, input->data, n * get_dtype_size(input->dtype));
        return;
    }
    #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n; i++) {
        if (IS_INT_TYPE(input->dtype)) {
            if (is_unsigned_integer_dtype(input->dtype)) {
                set_integer_value_wrapped(output, i, get_integer_value_as_uint64(input, i));
            } else {
                int64_t val = get_value_as_int64(input, i);
                uint64_t res = val < 0 ? (0ULL - (uint64_t)val) : (uint64_t)val;
                set_integer_value_wrapped(output, i, res);
            }
        } else {
            set_tensor_value_from_float(output, i, fabs(get_value_as_double(input, i)));
        }
    }
}

void exp_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        unary_f32_fast((const float*)input->data, (float*)output->data, input->size, 1);
        return;
    }
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) set_tensor_value_from_float(output, i, exp(get_value_as_double(input, i)));
}

void sigmoid_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        unary_f32_fast((const float*)input->data, (float*)output->data, input->size, 2);
        return;
    }
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        double val = get_value_as_double(input, i);
        set_tensor_value_from_float(output, i, val >= 0.0 ? 1.0 / (1.0 + exp(-val)) : exp(val) / (1.0 + exp(val)));
    }
}

void tanh_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        unary_f32_fast((const float*)input->data, (float*)output->data, input->size, 3);
        return;
    }
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) set_tensor_value_from_float(output, i, tanh(get_value_as_double(input, i)));
}

void sqrt_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        unary_f32_fast((const float*)input->data, (float*)output->data, input->size, 6);
        return;
    }
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) set_tensor_value_from_float(output, i, sqrt(get_value_as_double(input, i)));
}

void reciprocal_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        unary_f32_fast((const float*)input->data, (float*)output->data, input->size, 5);
        return;
    }
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) set_tensor_value_from_float(output, i, 1.0 / get_value_as_double(input, i));
}

void ceil_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        unary_f32_fast((const float*)input->data, (float*)output->data, input->size, 7);
        return;
    }
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) set_tensor_value_from_float(output, i, ceil(get_value_as_double(input, i)));
}

void floor_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        unary_f32_fast((const float*)input->data, (float*)output->data, input->size, 8);
        return;
    }
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) set_tensor_value_from_float(output, i, floor(get_value_as_double(input, i)));
}

UNARY_OP_IMPL(log_forward, log(val))
