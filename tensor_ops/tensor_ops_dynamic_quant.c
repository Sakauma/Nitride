#include "tensor_ops_internal.h"

void dynamic_quantize_linear_forward(const Tensor* x, Tensor* y, Tensor* y_scale, Tensor* y_zp) {
    if (!x || !y || !y_scale || !y_zp) return;
    float min_val = FLT_MAX;
    float max_val = -FLT_MAX;
    int all_zero = x->size > 0;

    for (size_t i = 0; i < x->size; i++) {
        float val = get_value_as_float(x, i);
        if (!isfinite(val) || val != 0.0f) all_zero = 0;
        if (val < min_val) min_val = val;
        if (val > max_val) max_val = val;
    }
    min_val = fminf(min_val, 0.0f);
    max_val = fmaxf(max_val, 0.0f);

    float range_f32 = max_val - min_val;

    float scale_f32 = all_zero ? (1.0f / 255.0f) : (range_f32 / 255.0f);
    if (scale_f32 == 0.0f) scale_f32 = 1.0f;

    float zp_float = 0.0f - min_val / scale_f32;

    zp_float = nearbyintf(zp_float);
    if (zp_float < 0.0f) zp_float = 0.0f;
    if (zp_float > 255.0f) zp_float = 255.0f;
    uint8_t zp = (uint8_t)zp_float;

    set_tensor_value_from_float(y_scale, 0, (double)scale_f32);

    if (y_zp->dtype == DTYPE_UINT8) {
        ((uint8_t*)y_zp->data)[0] = zp;
    } else {
        set_tensor_value_from_float(y_zp, 0, (double)zp);
    }

    _Pragma("omp parallel for")
    for (size_t i = 0; i < x->size; i++) {
        float val = get_value_as_float(x, i);
        float quotient = val / scale_f32;
        float q_val = rintf(quotient) + (float)zp;

        if (q_val < 0.0f) q_val = 0.0f;
        if (q_val > 255.0f) q_val = 255.0f;

        set_tensor_value_from_float(y, i, q_val);
    }
}
