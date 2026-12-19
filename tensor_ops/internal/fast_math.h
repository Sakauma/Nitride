#ifndef TENSOR_OPS_INTERNAL_FAST_MATH_H
#define TENSOR_OPS_INTERNAL_FAST_MATH_H

#include "../tensor_ops_internal.h"

TENSOR_ALWAYS_INLINE float fast_expf_core_clamped(float xc) {
    const float magic = 12582912.0f;
    float zb = xc * 1.4426950408889634f + magic;
    float z = zb - magic;
    uint32_t zb_bits = 0;
    memcpy(&zb_bits, &zb, sizeof(uint32_t));
    int32_t n = (int32_t)zb_bits - 0x4B400000;
    float r = (xc - z * 0.693145751953125f) - z * 1.428606765330187e-6f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.001388889f)))));
    int32_t n1 = n >> 1;
    int32_t n2 = n - n1;
    uint32_t u1 = ((uint32_t)(n1 + 127) & 0xFFU) << 23;
    uint32_t u2 = ((uint32_t)(n2 + 127) & 0xFFU) << 23;
    float s1 = 0.0f, s2 = 0.0f;
    memcpy(&s1, &u1, sizeof(float));
    memcpy(&s2, &u2, sizeof(float));
    return (p * s1) * s2;
}

TENSOR_ALWAYS_INLINE float fast_expf_ieee(float x) {
    float x_safe = (x >= -103.97208f && x <= 88.722839f) ? x : 0.0f;
    float res = fast_expf_core_clamped(x_safe);
    return isnan(x) ? NAN : (x > 88.722839f ? INFINITY : (x < -103.97208f ? 0.0f : res));
}

TENSOR_ALWAYS_INLINE float fast_sigmoidf_ieee(float x) {
    float ax = fabsf(x);
    float neg_ax = (ax <= 103.97208f) ? (-ax) : -103.97208f;
    float e = (ax <= 103.97208f) ? fast_expf_core_clamped(neg_ax) : 0.0f;
    float denom = 1.0f + e;
    float val = (x >= 0.0f) ? (1.0f / denom) : (e / denom);
    return isnan(x) ? NAN : val;
}

TENSOR_ALWAYS_INLINE float fast_tanhf_ieee(float x) {
    float ax = fabsf(x);
    float neg_2ax = (ax <= 44.36142f) ? (-2.0f * ax) : -88.72284f;
    float e2 = (ax <= 44.36142f) ? fast_expf_core_clamped(neg_2ax) : 0.0f;
    float t = (1.0f - e2) / (1.0f + e2);
    return isnan(x) ? NAN : copysignf(t, x);
}

TENSOR_ALWAYS_INLINE float fast_erff_ieee(float x) {
    float ax = fabsf(x);
    float ax_c = (ax < 4.0f) ? ax : 4.0f;
    float t = 1.0f / (1.0f + 0.3275911f * ax_c);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float res = (ax >= 4.0f) ? 1.0f : (1.0f - poly * fast_expf_core_clamped(-ax_c * ax_c));
    return isnan(x) ? NAN : copysignf(res, x);
}

TENSOR_ALWAYS_INLINE float fast_swishf_ieee(float x, float alpha) {
    float z = alpha * x;
    float sig = fast_sigmoidf_ieee(z);
    float prod = (z < -103.97208f) ? 0.0f : (x * sig);
    return (isnan(x) || isnan(alpha) || isnan(z)) ? NAN : prod;
}

TENSOR_ALWAYS_INLINE float fast_geluf_exact_ieee(float x) {
    float e = fast_erff_ieee(x * 0.70710678f);
    float res = (x < -10.0f) ? 0.0f : (0.5f * x * (1.0f + e));
    return isnan(x) ? NAN : res;
}

TENSOR_ALWAYS_INLINE float fast_geluf_tanh_ieee(float x) {
    float xc = (x >= -10.0f && x <= 10.0f) ? x : (x > 10.0f ? 10.0f : -10.0f);
    float inner = 0.79788456f * (xc + 0.044715f * xc * xc * xc);
    float th = fast_tanhf_ieee(inner);
    float res = (x < -10.0f) ? 0.0f : (x > 10.0f ? x : (0.5f * x * (1.0f + th)));
    return isnan(x) ? NAN : res;
}

TENSOR_ALWAYS_INLINE float fast_softplusf_ieee(float x) {
    if (isnan(x)) return NAN;
    if (x > 20.0f) return x;
    if (x < -30.0f) return fast_expf_ieee(x);
    float ax = fabsf(x);
    float e = fast_expf_core_clamped(-ax);
    return (x > 0.0f ? x : 0.0f) + log1pf(e);
}

TENSOR_ALWAYS_INLINE float fast_mishf_ieee(float x) {
    if (isnan(x)) return NAN;
    if (x < -30.0f) return 0.0f;
    if (x > 20.0f) return x;
    float sp = fast_softplusf_ieee(x);
    return x * fast_tanhf_ieee(sp);
}

TENSOR_ALWAYS_INLINE float fast_hard_swishf_ieee(float x) {
    float u = x * 0.16666667f + 0.5f;
    float cl = u < 0.0f ? 0.0f : (u > 1.0f ? 1.0f : u);
    return isnan(x) ? NAN : (x * cl);
}

#endif
