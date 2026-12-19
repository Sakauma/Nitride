#include "tensor_ops_internal.h"

static inline float round_to_ln_dtype(float v, DataType dt) {
    if (dt == DTYPE_FLOAT16) return float16_to_float(float_to_float16(v));
    if (dt == DTYPE_BFLOAT16) return bfloat16_to_float(float_to_bfloat16(v));
    return v;
}

static void layer_norm_float_stash_impl(const Tensor* input, const Tensor* scale, const Tensor* B,
                                        Tensor* output, Tensor* mean_output, Tensor* inv_std_output,
                                        int axis, float epsilon) {
    if (!input || !output) return;
    int ndim = input->ndim;
    if (axis < 0) axis += ndim;
    if (axis < 0 || axis >= ndim) return;
    size_t norm_dim = 1;
    for (int i = axis; i < ndim; i++) norm_dim *= (size_t)input->shape[i];
    size_t outer_size = 1;
    for (int i = 0; i < axis; i++) outer_size *= (size_t)input->shape[i];
    if (norm_dim == 0) return;

    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32 &&
        (!scale || !scale->data || scale->dtype == DTYPE_FLOAT32) &&
        (!B || !B->data || B->dtype == DTYPE_FLOAT32) &&
        (!mean_output || mean_output->dtype == DTYPE_FLOAT32) &&
        (!inv_std_output || inv_std_output->dtype == DTYPE_FLOAT32)) {
        const float* __restrict px = (const float*)input->data;
        const float* __restrict ps = (scale && scale->data) ? (const float*)scale->data : NULL;
        const float* __restrict pb = (B && B->data) ? (const float*)B->data : NULL;
        float* __restrict py = (float*)output->data;
        float* __restrict pm = mean_output ? (float*)mean_output->data : NULL;
        float* __restrict pi = inv_std_output ? (float*)inv_std_output->data : NULL;
        float inv_n = 1.0f / (float)norm_dim;

        #pragma omp parallel for if(outer_size * norm_dim >= TENSOR_OMP_THRESHOLD)
        for (size_t row = 0; row < outer_size; row++) {
            const float* __restrict xr = px + row * norm_dim;
            float* __restrict yr = py + row * norm_dim;
            float sum = 0.0f;
            for (size_t col = 0; col < norm_dim; col++) sum += xr[col];
            float mean = sum * inv_n;
            float sq_sum = 0.0f;
            for (size_t col = 0; col < norm_dim; col++) {
                float d = xr[col] - mean;
                sq_sum += d * d;
            }
            float inv_std = 1.0f / sqrtf(sq_sum * inv_n + epsilon);
            if (pm) pm[row] = mean;
            if (pi) pi[row] = inv_std;
            if (ps && pb) {
                for (size_t col = 0; col < norm_dim; col++) yr[col] = (xr[col] - mean) * inv_std * ps[col] + pb[col];
            } else if (ps) {
                for (size_t col = 0; col < norm_dim; col++) yr[col] = (xr[col] - mean) * inv_std * ps[col];
            } else if (pb) {
                for (size_t col = 0; col < norm_dim; col++) yr[col] = (xr[col] - mean) * inv_std + pb[col];
            } else {
                for (size_t col = 0; col < norm_dim; col++) yr[col] = (xr[col] - mean) * inv_std;
            }
        }
        return;
    }

    #pragma omp parallel for if(outer_size * norm_dim >= TENSOR_OMP_THRESHOLD)
    for (size_t row = 0; row < outer_size; row++) {
        size_t offset = row * norm_dim;
        float sum = 0.0f;
        for (size_t col = 0; col < norm_dim; col++) sum = sum + get_value_as_float(input, offset + col);
        float mean = sum / (float)norm_dim;
        float square_sum = 0.0f;
        for (size_t col = 0; col < norm_dim; col++) {
            float diff = get_value_as_float(input, offset + col) - mean;
            float square = diff * diff;
            square_sum = square_sum + square;
        }
        float variance = square_sum / (float)norm_dim;
        float inv_std = 1.0f / sqrtf(variance + epsilon);
        if (mean_output) set_tensor_value_from_float(mean_output, row, mean);
        if (inv_std_output) set_tensor_value_from_float(inv_std_output, row, inv_std);
        for (size_t col = 0; col < norm_dim; col++) {
            float diff = get_value_as_float(input, offset + col) - mean;
            float normalized = diff * inv_std;
            if (input->dtype == DTYPE_FLOAT32) {
                float y = normalized;
                if (scale) y = y * get_value_as_float(scale, col);
                if (B) y = y + get_value_as_float(B, col);
                set_tensor_value_from_float(output, offset + col, y);
            } else if (input->dtype == DTYPE_FLOAT16 || input->dtype == DTYPE_BFLOAT16) {
                float y = round_to_ln_dtype(normalized, input->dtype);
                if (scale) {
                    float sv = get_value_as_float(scale, col);
                    DataType stage_dt = (scale->dtype == DTYPE_FLOAT32 || scale->dtype == DTYPE_FLOAT64) ? DTYPE_FLOAT32 : input->dtype;
                    y = round_to_ln_dtype(y * sv, stage_dt);
                }
                if (B) {
                    float bv = get_value_as_float(B, col);
                    DataType stage_dt = (B->dtype == DTYPE_FLOAT32 || B->dtype == DTYPE_FLOAT64) ? DTYPE_FLOAT32 : input->dtype;
                    y = round_to_ln_dtype(y + bv, stage_dt);
                }
                set_tensor_value_from_float(output, offset + col, (double)y);
            } else {
                double y = (double)normalized;
                if (scale) y *= get_value_as_double(scale, col);
                if (B) y += get_value_as_double(B, col);
                set_tensor_value_from_float(output, offset + col, y);
            }
        }
    }
}

void layer_norm_float_stash_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                                    Tensor* output, int axis, float epsilon) {
    layer_norm_float_stash_impl(input, scale, B, output, NULL, NULL, axis, epsilon);
}

void layer_norm_float_stash_multi_output_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                                                 Tensor* output, Tensor* mean_output, Tensor* inv_std_output,
                                                 int axis, float epsilon) {
    if (!mean_output || !inv_std_output) return;
    layer_norm_float_stash_impl(input, scale, B, output, mean_output, inv_std_output, axis, epsilon);
}
