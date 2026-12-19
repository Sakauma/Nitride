#ifndef TENSOR_OPS_INTERNAL_WINDOW_H
#define TENSOR_OPS_INTERNAL_WINDOW_H

#include "../tensor_ops_internal.h"

static int64_t get_window_size(const Tensor* size_tensor) {
    if (!size_tensor) return 0;
    return get_value_as_int64(size_tensor, 0);
}

#endif
