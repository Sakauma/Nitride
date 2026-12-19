#include "verify_common.cuh"

#ifndef VERIFY_RANDOM_COMMON_CUH
#define VERIFY_RANDOM_COMMON_CUH

#include <math.h>
#include <stdint.h>

#define VERIFY_RANDOM_TWO_PI 6.283185307179586476925286766559

__device__ __forceinline__ uint32_t verify_random_lcg_next(uint32_t state) {
    return (state * 1103515245u + 12345u) & 0x7fffffffu;
}

__device__ __forceinline__ uint32_t verify_random_state_for_index(uint32_t seed, int index) {
    return seed ^ (uint32_t)index;
}

__device__ __forceinline__ double verify_random_uniform01(uint32_t seed, int index) {
    uint32_t state = verify_random_state_for_index(seed, index);
    uint32_t r = verify_random_lcg_next(state);
    return (double)r / 2147483648.0;
}

__device__ __forceinline__ double verify_random_normal01(uint32_t seed, int index) {
    uint32_t state = verify_random_state_for_index(seed, index);
    uint32_t r1 = verify_random_lcg_next(state);
    uint32_t r2 = verify_random_lcg_next(r1);
    double u1 = ((double)r1 + 1.0) / 2147483649.0;
    double u2 = ((double)r2 + 1.0) / 2147483649.0;
    return sqrt(-2.0 * log(u1)) * cos(VERIFY_RANDOM_TWO_PI * u2);
}

#endif
