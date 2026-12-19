#ifndef TENSOR_OPS_INTERNAL_SEQUENCE_H
#define TENSOR_OPS_INTERNAL_SEQUENCE_H

#include "../tensor_ops_internal.h"

static int tensor_scalar_equal(const Tensor* tensor, size_t lhs, size_t rhs) {
    if (!tensor || !tensor->data) return 0;
    if (IS_INT_TYPE(tensor->dtype)) {
        return compare_integer_values_exact(tensor, lhs, tensor, rhs) == 0;
    }
    double a = get_value_as_double(tensor, lhs);
    double b = get_value_as_double(tensor, rhs);
    if (isnan(a) && isnan(b)) return 1;
    return a == b;
}

static int tensor_scalar_compare(const Tensor* tensor, size_t lhs, size_t rhs) {
    if (IS_INT_TYPE(tensor->dtype)) {
        return compare_integer_values_exact(tensor, lhs, tensor, rhs);
    }
    double a = get_value_as_double(tensor, lhs);
    double b = get_value_as_double(tensor, rhs);
    int a_nan = isnan(a);
    int b_nan = isnan(b);
    if (a_nan && b_nan) return 0;
    if (a_nan) return 1;
    if (b_nan) return -1;
    return (a > b) - (a < b);
}

static double hz_to_mel(double frequency) {
    return 2595.0 * log10(1.0 + frequency / 700.0);
}

static double mel_to_hz(double mel) {
    return 700.0 * (pow(10.0, mel / 2595.0) - 1.0);
}

#endif
