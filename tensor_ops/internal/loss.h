#ifndef TENSOR_OPS_INTERNAL_LOSS_H
#define TENSOR_OPS_INTERNAL_LOSS_H

#include "../tensor_ops_internal.h"

static size_t loss_spatial_size(const Tensor* input) {
    size_t spatial = 1;
    for (int i = 2; i < input->ndim; i++) spatial *= (size_t)input->shape[i];
    return spatial;
}

static double loss_target_weight(const Tensor* weight, int64_t cls) {
    if (!weight) return 1.0;
    return get_value_as_double(weight, (size_t)cls);
}

#endif
