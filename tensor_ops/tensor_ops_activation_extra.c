#include "internal/fast_math.h"

static inline double clamp01_nan_safe(double x) {
    if (isnan(x)) return NAN;
    if (x < 0.0) return 0.0;
    if (x > 1.0) return 1.0;
    return x;
}

static inline double softplus_overflow_safe(double x) {
    if (isnan(x)) return NAN;
    if (isinf(x)) return x > 0.0 ? INFINITY : 0.0;
    return (x > 0.0 ? x : 0.0) + log1p(exp(-fabs(x)));
}

static inline double gelu_exact_value(double val) {
    return 0.5 * val * (1.0 + erf(val * M_SQRT1_2));
}

static inline double gelu_tanh_value(double val) {
    const double sqrt_2_over_pi = 0.7978845608028654;
    return 0.5 * val * (1.0 + tanh(sqrt_2_over_pi * (val + 0.044715 * val * val * val)));
}

#define ACT_F32_VEC_CASE(CASE_ID, EXPR) \
    case CASE_ID: \
        _Pragma("omp parallel for if(n >= TENSOR_OMP_THRESHOLD)") \
        for (size_t i = 0; i < n; ++i) { \
            float x = in_p[i]; \
            out_p[i] = (EXPR); \
        } \
        break

TENSOR_TARGET_CLONES
static void activation_extra_f32_fast(
    const float* __restrict in_p, float* __restrict out_p, size_t n, int op, float p0, float p1
) {
    switch (op) {
        ACT_F32_VEC_CASE(0, fast_swishf_ieee(x, p0));
        ACT_F32_VEC_CASE(1, fast_geluf_exact_ieee(x));
        ACT_F32_VEC_CASE(2, fast_geluf_tanh_ieee(x));
        ACT_F32_VEC_CASE(3, fast_hard_swishf_ieee(x));
        case 4:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) {
                float x = in_p[i];
                float u = p0 * x + p1;
                float cl = u < 0.0f ? 0.0f : (u > 1.0f ? 1.0f : u);
                out_p[i] = isnan(x) ? NAN : cl;
            }
            break;
        ACT_F32_VEC_CASE(5, fast_softplusf_ieee(x));
        ACT_F32_VEC_CASE(6, fast_mishf_ieee(x));
        ACT_F32_VEC_CASE(7, fast_erff_ieee(x));
        default:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) {
                float x = in_p[i];
                float v = p1 * (x > 0.0f ? x : p0 * (fast_expf_ieee(x) - 1.0f));
                out_p[i] = isnan(x) ? NAN : v;
            }
            break;
    }
}

void selu_forward(const Tensor* input, Tensor* output, float alpha, float gamma) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        activation_extra_f32_fast((const float*)input->data, (float*)output->data, input->size, 8, alpha, gamma);
        return;
    }
    double a = (double)alpha, g = (double)gamma;
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        double val = get_value_as_double(input, i);
        set_tensor_value_from_float(output, i, isnan(val) ? NAN : (g * ((val > 0.0) ? val : a * expm1(val))));
    }
}

void hard_sigmoid_forward(const Tensor* input, Tensor* output, float alpha, float beta) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        activation_extra_f32_fast((const float*)input->data, (float*)output->data, input->size, 4, alpha, beta);
        return;
    }
    double a = (double)alpha, b = (double)beta;
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        set_tensor_value_from_float(output, i, clamp01_nan_safe(a * get_value_as_double(input, i) + b));
    }
}

void softplus_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        activation_extra_f32_fast((const float*)input->data, (float*)output->data, input->size, 5, 0.0f, 0.0f);
        return;
    }
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) set_tensor_value_from_float(output, i, softplus_overflow_safe(get_value_as_double(input, i)));
}

UNARY_OP_IMPL(softsign_forward, (isinf(val) ? (val > 0.0 ? 1.0 : -1.0) : (val / (1.0 + fabs(val)))))

void hard_swish_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        activation_extra_f32_fast((const float*)input->data, (float*)output->data, input->size, 3, 0.0f, 0.0f);
        return;
    }
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        double val = get_value_as_double(input, i);
        set_tensor_value_from_float(output, i, val * clamp01_nan_safe(val / 6.0 + 0.5));
    }
}

void swish_forward(const Tensor* input, Tensor* output, float alpha) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        activation_extra_f32_fast((const float*)input->data, (float*)output->data, input->size, 0, alpha, 0.0f);
        return;
    }
    double a = (double)alpha;
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        double val = get_value_as_double(input, i);
        double z = a * val;
        double sigmoid = z >= 0.0 ? 1.0 / (1.0 + exp(-z)) : exp(z) / (1.0 + exp(z));
        set_tensor_value_from_float(output, i, val * sigmoid);
    }
}

void shrink_forward(const Tensor* input, Tensor* output, float bias, float lambd) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    double b = (double)bias, l = (double)lambd;
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        double val = get_value_as_double(input, i);
        double res = isnan(val) ? NAN : ((val < -l) ? (val + b) : ((val > l) ? (val - b) : 0.0));
        set_tensor_value_from_float(output, i, res);
    }
}

UNARY_OP_IMPL(acos_forward, acos(val))
UNARY_OP_IMPL(asin_forward, asin(val))
UNARY_OP_IMPL(cosh_forward, cosh(val))
UNARY_OP_IMPL(sinh_forward, sinh(val))
UNARY_OP_IMPL(asinh_forward, asinh(val))
UNARY_OP_IMPL(acosh_forward, acosh(val))
UNARY_OP_IMPL(atanh_forward, atanh(val))

void bitwise_and_forward(const Tensor* A, const Tensor* B, Tensor* O) {
    if (!A || !B || !O || !A->data || !B->data || !O->data || A->size != O->size || B->size != O->size) return;
    BINARY_OP_INT_LOGIC(op_bitwise_and);
}

void bitwise_or_forward(const Tensor* A, const Tensor* B, Tensor* O) {
    if (!A || !B || !O || !A->data || !B->data || !O->data || A->size != O->size || B->size != O->size) return;
    BINARY_OP_INT_LOGIC(op_bitwise_or);
}

void bitwise_xor_forward(const Tensor* A, const Tensor* B, Tensor* O) {
    if (!A || !B || !O || !A->data || !B->data || !O->data || A->size != O->size || B->size != O->size) return;
    BINARY_OP_INT_LOGIC(op_bitwise_xor);
}

void bitwise_not_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        uint64_t res = ~get_integer_value_as_uint64(input, i);
        if (IS_INT_TYPE(output->dtype)) set_integer_value_wrapped(output, i, res);
        else set_tensor_value_from_int(output, i, (int64_t)res);
    }
}

void bit_shift_forward(const Tensor* A, const Tensor* B, Tensor* O, int direction) {
    if (!A || !B || !O || !A->data || !B->data || !O->data || A->size != O->size || B->size != O->size) return;
    if (direction == 0) { BINARY_OP_INT_LOGIC(op_shift_left); }
    else { BINARY_OP_INT_LOGIC(op_shift_right); }
}

void isinf_forward(const Tensor* input, Tensor* output, int detect_pos, int detect_neg) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        double val = get_value_as_double(input, i);
        int res = isinf(val) ? ((val > 0 && detect_pos) || (val < 0 && detect_neg)) : 0;
        set_tensor_value_from_int(output, i, res);
    }
}

UNARY_OP_IMPL(round_forward, rint(val))

void erf_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        activation_extra_f32_fast((const float*)input->data, (float*)output->data, input->size, 7, 0.0f, 0.0f);
        return;
    }
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) set_tensor_value_from_float(output, i, erf(get_value_as_double(input, i)));
}

void gelu_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        activation_extra_f32_fast((const float*)input->data, (float*)output->data, input->size, 1, 0.0f, 0.0f);
        return;
    }
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) set_tensor_value_from_float(output, i, gelu_exact_value(get_value_as_double(input, i)));
}

void gelu_forward_mode(const Tensor* input, Tensor* output, int approximate_mode) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        activation_extra_f32_fast((const float*)input->data, (float*)output->data, input->size, approximate_mode == 1 ? 2 : 1, 0.0f, 0.0f);
        return;
    }
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        double val = get_value_as_double(input, i);
        set_tensor_value_from_float(output, i, approximate_mode == 1 ? gelu_tanh_value(val) : gelu_exact_value(val));
    }
}

void mish_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        activation_extra_f32_fast((const float*)input->data, (float*)output->data, input->size, 6, 0.0f, 0.0f);
        return;
    }
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        double val = get_value_as_double(input, i);
        double sp = softplus_overflow_safe(val);
        set_tensor_value_from_float(output, i, (isinf(val) && val < 0.0) ? 0.0 : (val * tanh(sp)));
    }
}

void binarizer_forward(const Tensor* input, Tensor* output, float threshold) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    double t = (double)threshold;
    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        set_tensor_value_from_float(output, i, (get_value_as_double(input, i) > t) ? 1.0 : 0.0);
    }
}
