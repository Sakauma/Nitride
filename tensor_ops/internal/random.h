#ifndef TENSOR_OPS_INTERNAL_RANDOM_H
#define TENSOR_OPS_INTERNAL_RANDOM_H

#include "../tensor_ops_internal.h"

static uint32_t simple_lcg(uint32_t* state);

static uint32_t simple_lcg(uint32_t* state) {
    *state = (*state * 1103515245 + 12345) & 0x7FFFFFFF;
    return *state;
}

#endif
