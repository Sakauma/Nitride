#ifndef TENSOR_OPS_INTERNAL_SORT_H
#define TENSOR_OPS_INTERNAL_SORT_H

#include "../tensor_ops_internal.h"

typedef struct {
    double value;
    uint64_t raw_value;
    int64_t signed_value;
    int64_t index;
} TopKElement;

#endif
