#include "internal/fast_math.h"

TENSOR_TARGET_CLONES
static void elem_act_f32_fast(const float* __restrict px, const float* __restrict ps, float* __restrict py, size_t n, int op, float alpha) {
    switch (op) {
        case 0:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) {
                float x = px[i], s = ps[i];
                py[i] = isnan(x) ? NAN : (x >= 0.0f ? x : x * s);
            }
            break;
        case 1:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) {
                float x = px[i];
                py[i] = isnan(x) ? NAN : (x > 0.0f ? x : alpha * (fast_expf_ieee(x) - 1.0f));
            }
            break;
        case 2:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) {
                float x = px[i];
                py[i] = isnan(x) ? NAN : (x >= 0.0f ? x : alpha * x);
            }
            break;
        case 3:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) {
                float x = px[i];
                py[i] = isnan(x) ? NAN : (x > alpha ? x : 0.0f);
            }
            break;
        default: {
            float inv_a = 1.0f / alpha;
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) {
                float x = px[i];
                py[i] = isnan(x) ? NAN : (x >= 0.0f ? x : alpha * (fast_expf_ieee(x * inv_a) - 1.0f));
            }
            break;
        }
    }
}

void prelu_forward(const Tensor* input, const Tensor* slope, Tensor* output) {
    if (!input || !slope || !output || !input->data || !slope->data || !output->data) return;
    if (input->size != output->size || slope->size != output->size || output->size == 0) return;
    if (input->dtype == DTYPE_FLOAT32 && slope->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        elem_act_f32_fast((const float*)input->data, (const float*)slope->data, (float*)output->data, output->size, 0, 0.0f);
        return;
    }

    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        double x = get_value_as_double(input, i);
        double s = get_value_as_double(slope, i);
        double y = isnan(x) ? NAN : (x >= 0.0 ? x : x * s);
        set_tensor_value_from_float(output, i, y);
    }
}

void clip_forward(const Tensor* input, Tensor* output, const Tensor* min_t, const Tensor* max_t) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (output->size == 0) return;

    int has_min = (min_t && min_t->data && min_t->size > 0);
    int has_max = (max_t && max_t->data && max_t->size > 0);

    if (is_integer_dtype(output->dtype) && is_integer_dtype(input->dtype)) {
        int unsigned_path = is_unsigned_integer_dtype(output->dtype);
        #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
        for (size_t i = 0; i < output->size; i++) {
            size_t min_idx = (has_min && min_t->size == output->size) ? i : 0;
            size_t max_idx = (has_max && max_t->size == output->size) ? i : 0;
            if (unsigned_path) {
                uint64_t val = get_integer_value_as_uint64(input, i);
                if (has_min) {
                    uint64_t min_val = get_integer_value_as_uint64(min_t, min_idx);
                    if (val < min_val) val = min_val;
                }
                if (has_max) {
                    uint64_t max_val = get_integer_value_as_uint64(max_t, max_idx);
                    if (val > max_val) val = max_val;
                }
                set_integer_value_wrapped(output, i, val);
            } else {
                int64_t val = get_value_as_int64(input, i);
                if (has_min) {
                    int64_t min_val = get_value_as_int64(min_t, min_idx);
                    if (val < min_val) val = min_val;
                }
                if (has_max) {
                    int64_t max_val = get_value_as_int64(max_t, max_idx);
                    if (val > max_val) val = max_val;
                }
                set_integer_value_wrapped(output, i, (uint64_t)val);
            }
        }
        return;
    }

    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        size_t min_idx = (has_min && min_t->size == output->size) ? i : 0;
        size_t max_idx = (has_max && max_t->size == output->size) ? i : 0;
        double val = get_value_as_double(input, i);
        if (!isnan(val)) {
            if (has_min) {
                double min_val = get_value_as_double(min_t, min_idx);
                if (isnan(min_val)) val = NAN;
                else if (val < min_val) val = min_val;
            }
            if (!isnan(val) && has_max) {
                double max_val = get_value_as_double(max_t, max_idx);
                if (isnan(max_val)) val = NAN;
                else if (val > max_val) val = max_val;
            }
        }
        set_tensor_value_from_float(output, i, val);
    }
}

void elu_forward(const Tensor* input, Tensor* output, float alpha) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        elem_act_f32_fast((const float*)input->data, NULL, (float*)output->data, output->size, 1, alpha);
        return;
    }
    double a = (double)alpha;
    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        double val = get_value_as_double(input, i);
        set_tensor_value_from_float(output, i, isnan(val) ? NAN : ((val > 0.0) ? val : a * expm1(val)));
    }
}

void leaky_relu_forward(const Tensor* input, Tensor* output, float alpha) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        elem_act_f32_fast((const float*)input->data, NULL, (float*)output->data, output->size, 2, alpha);
        return;
    }
    double a = (double)alpha;
    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        double val = get_value_as_double(input, i);
        set_tensor_value_from_float(output, i, isnan(val) ? NAN : ((val >= 0.0) ? val : a * val));
    }
}

void thresholded_relu_forward(const Tensor* input, Tensor* output, float alpha) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        elem_act_f32_fast((const float*)input->data, NULL, (float*)output->data, output->size, 3, alpha);
        return;
    }
    double a = (double)alpha;
    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        double val = get_value_as_double(input, i);
        set_tensor_value_from_float(output, i, isnan(val) ? NAN : ((val > a) ? val : 0.0));
    }
}

void celu_forward(const Tensor* input, Tensor* output, float alpha) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32 && fabsf(alpha) > 1e-12f) {
        elem_act_f32_fast((const float*)input->data, NULL, (float*)output->data, output->size, 4, alpha);
        return;
    }
    double a = (double)alpha;
    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        double val = get_value_as_double(input, i);
        set_tensor_value_from_float(output, i, isnan(val) ? NAN : ((val >= 0.0) ? val : a * expm1(val / a)));
    }
}
