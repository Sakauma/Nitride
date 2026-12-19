#ifndef TENSOR_OPS_INTERNAL_SPECTRAL_TRANSFORM_H
#define TENSOR_OPS_INTERNAL_SPECTRAL_TRANSFORM_H

#include "../tensor_ops_internal.h"

static size_t complex_tensor_index(const Tensor* tensor, const int* coords, int component) {
    int complex_rank = tensor->ndim - 1;
    size_t idx = 0;
    for (int d = 0; d < complex_rank; d++) {
        idx = idx * (size_t)tensor->shape[d] + (size_t)coords[d];
    }
    return idx * (size_t)tensor->shape[complex_rank] + (size_t)component;
}

static void get_complex_value(const Tensor* tensor, const int* coords, double* real, double* imag) {
    *real = get_value_as_double(tensor, complex_tensor_index(tensor, coords, 0));
    *imag = 0.0;
    if (tensor->shape[tensor->ndim - 1] == 2) {
        *imag = get_value_as_double(tensor, complex_tensor_index(tensor, coords, 1));
    }
}

static int normalize_complex_axis(int axis, int complex_rank) {
    if (axis < 0) axis += complex_rank + 1;
    return axis;
}

#endif
