#ifndef TENSOR_OPS_INTERNAL_TRIG_H
#define TENSOR_OPS_INTERNAL_TRIG_H

#include "../tensor_ops_internal.h"
#include <pthread.h>

#define COS_LUT_SIZE 4096

#define COS_LUT_BITS 12

static double cos_lut[COS_LUT_SIZE + 1];

static int cos_lut_initialized = 0;

static pthread_mutex_t cos_lut_mutex = PTHREAD_MUTEX_INITIALIZER;

static inline double cos_lut_lookup(double x) {
    if (!isfinite(x)) {
        return NAN;
    }
    if (!cos_lut_initialized) {
        init_cos_lut();
    }
    double reduced = fmod(fabs(x), TWO_PI);
    if (!isfinite(reduced) || reduced < 0.0) {
        reduced = 0.0;
    }
    double idx_f = reduced * COS_LUT_SIZE / TWO_PI;
    int idx = (int)idx_f;
    double frac = idx_f - (double)idx;
    if (idx < 0) {
        idx = 0;
        frac = 0.0;
    } else if (idx >= COS_LUT_SIZE) {
        idx = COS_LUT_SIZE - 1;
        frac = 0.0;
    }
    return cos_lut[idx] * (1.0 - frac) + cos_lut[idx + 1] * frac;
}

#endif
