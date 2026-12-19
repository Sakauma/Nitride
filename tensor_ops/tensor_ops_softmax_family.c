#include "tensor_ops_internal.h"

static int parse_softmax_axes(const Tensor* input, const Tensor* output, int* axis,
                              int* outer_dim, int* inner_dim, int* remaining_dim) {
    if (!input || !output || !input->data || !output->data) return 0;
    if (input->size != output->size || input->ndim <= 0 || input->size == 0) return 0;
    int ax = *axis;
    if (ax < 0) ax += input->ndim;
    if (ax < 0 || ax >= input->ndim) return 0;
    int inner = input->shape[ax];
    if (inner <= 0) return 0;
    int outer = 1;
    for (int i = 0; i < ax; i++) outer *= input->shape[i];
    int rem = 1;
    for (int i = ax + 1; i < input->ndim; i++) rem *= input->shape[i];
    if (outer <= 0 || rem <= 0) return 0;
    *axis = ax;
    *outer_dim = outer;
    *inner_dim = inner;
    *remaining_dim = rem;
    return 1;
}

TENSOR_TARGET_CLONES
static void softmax_f32_rows(const float* __restrict in_ptr, float* __restrict out_ptr, int row_start, int row_end, int inner_dim) {
    for (int i = row_start; i < row_end; ++i) {
        const float* __restrict in_row = in_ptr + (size_t)i * (size_t)inner_dim;
        float* __restrict out_row = out_ptr + (size_t)i * (size_t)inner_dim;
        float max_lanes[16];
        int nan_lanes[16] = {0};
        for (int k = 0; k < 16; ++k) max_lanes[k] = -INFINITY;
        int j = 0;
        for (; j + 16 <= inner_dim; j += 16) {
            for (int k = 0; k < 16; ++k) {
                float v = in_row[j + k];
                nan_lanes[k] += (v != v);
                if (v > max_lanes[k]) max_lanes[k] = v;
            }
        }
        float max_val = -INFINITY;
        int nan_count = 0;
        for (int k = 0; k < 16; ++k) {
            nan_count += nan_lanes[k];
            if (max_lanes[k] > max_val) max_val = max_lanes[k];
        }
        for (; j < inner_dim; ++j) {
            float v = in_row[j];
            nan_count += (v != v);
            if (v > max_val) max_val = v;
        }
        if (nan_count != 0 || !isfinite(max_val)) {
            for (int c = 0; c < inner_dim; ++c) out_row[c] = NAN;
            continue;
        }
        float sum_lanes[16] = {0.0f};
        j = 0;
        for (; j + 16 <= inner_dim; j += 16) {
            for (int k = 0; k < 16; ++k) {
                float e = fast_expf_neg_finite(in_row[j + k] - max_val);
                out_row[j + k] = e;
                sum_lanes[k] += e;
            }
        }
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) sum_lanes[k] += sum_lanes[k + 8];
        for (int k = 0; k < 4; ++k) sum_lanes[k] += sum_lanes[k + 4];
        sum = (sum_lanes[0] + sum_lanes[2]) + (sum_lanes[1] + sum_lanes[3]);
        for (; j < inner_dim; ++j) {
            float e = fast_expf_neg_finite(in_row[j] - max_val);
            out_row[j] = e;
            sum += e;
        }
        float inv_sum = 1.0f / sum;
        for (int c = 0; c < inner_dim; ++c) out_row[c] *= inv_sum;
    }
}

TENSOR_TARGET_CLONES
static void log_softmax_f32_rows(const float* __restrict in_ptr, float* __restrict out_ptr, int row_start, int row_end, int inner_dim) {
    for (int i = row_start; i < row_end; ++i) {
        const float* __restrict in_row = in_ptr + (size_t)i * (size_t)inner_dim;
        float* __restrict out_row = out_ptr + (size_t)i * (size_t)inner_dim;
        float max_val = -INFINITY;
        int nan_count = 0;
        for (int j = 0; j < inner_dim; ++j) {
            float v = in_row[j];
            nan_count += (v != v);
            if (v > max_val) max_val = v;
        }
        if (nan_count != 0 || !isfinite(max_val)) {
            for (int c = 0; c < inner_dim; ++c) out_row[c] = NAN;
            continue;
        }
        float sum_lanes[16] = {0.0f};
        int j = 0;
        for (; j + 16 <= inner_dim; j += 16) {
            for (int k = 0; k < 16; ++k) {
                sum_lanes[k] += fast_expf_neg_finite(in_row[j + k] - max_val);
            }
        }
        for (int k = 0; k < 8; ++k) sum_lanes[k] += sum_lanes[k + 8];
        for (int k = 0; k < 4; ++k) sum_lanes[k] += sum_lanes[k + 4];
        float sum = (sum_lanes[0] + sum_lanes[2]) + (sum_lanes[1] + sum_lanes[3]);
        for (; j < inner_dim; ++j) sum += fast_expf_neg_finite(in_row[j] - max_val);
        float log_sum = logf(sum);
        for (int c = 0; c < inner_dim; ++c) out_row[c] = (in_row[c] - max_val) - log_sum;
    }
}

void softmax_forward(const Tensor* input, Tensor* output, int axis) {
    int outer_dim = 0, inner_dim = 0, remaining_dim = 0;
    if (!parse_softmax_axes(input, output, &axis, &outer_dim, &inner_dim, &remaining_dim)) return;

    if (remaining_dim == 1 && input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        const float* __restrict in_ptr = (const float*)input->data;
        float* __restrict out_ptr = (float*)output->data;
        if (input->size < 32768 || outer_dim < 2) {
            softmax_f32_rows(in_ptr, out_ptr, 0, outer_dim, inner_dim);
        } else {
            int nt = omp_get_max_threads();
            if (nt < 1) nt = 1;
            int chunk = (outer_dim + nt - 1) / nt;
            #pragma omp parallel for schedule(static, 1)
            for (int t = 0; t < nt; ++t) {
                int s = t * chunk;
                if (s < outer_dim) {
                    int e = s + chunk;
                    if (e > outer_dim) e = outer_dim;
                    softmax_f32_rows(in_ptr, out_ptr, s, e, inner_dim);
                }
            }
        }
        return;
    }

    #pragma omp parallel for collapse(2) if(input->size >= TENSOR_OMP_THRESHOLD)
    for (int i = 0; i < outer_dim; i++) {
        for (int k = 0; k < remaining_dim; k++) {
            double max_val = -INFINITY;
            int has_nan = 0;
            for (int j = 0; j < inner_dim; j++) {
                size_t idx = ((size_t)i * (size_t)inner_dim + (size_t)j) * (size_t)remaining_dim + (size_t)k;
                double val = get_value_as_double(input, idx);
                if (isnan(val)) {
                    has_nan = 1;
                    break;
                }
                if (val > max_val) max_val = val;
            }
            if (has_nan || max_val == -INFINITY) {
                for (int j = 0; j < inner_dim; j++) {
                    size_t idx = ((size_t)i * (size_t)inner_dim + (size_t)j) * (size_t)remaining_dim + (size_t)k;
                    set_tensor_value_from_float(output, idx, NAN);
                }
                continue;
            }
            double sum = 0.0;
            for (int j = 0; j < inner_dim; j++) {
                size_t idx = ((size_t)i * (size_t)inner_dim + (size_t)j) * (size_t)remaining_dim + (size_t)k;
                sum += exp(get_value_as_double(input, idx) - max_val);
            }
            for (int j = 0; j < inner_dim; j++) {
                size_t idx = ((size_t)i * (size_t)inner_dim + (size_t)j) * (size_t)remaining_dim + (size_t)k;
                double res = exp(get_value_as_double(input, idx) - max_val) / sum;
                set_tensor_value_from_float(output, idx, res);
            }
        }
    }
}

void hardmax_forward(const Tensor* input, Tensor* output, int axis) {
    int outer_dim = 0, inner_dim = 0, remaining_dim = 0;
    if (!parse_softmax_axes(input, output, &axis, &outer_dim, &inner_dim, &remaining_dim)) return;

    #pragma omp parallel for collapse(2) if(input->size >= TENSOR_OMP_THRESHOLD)
    for (int i = 0; i < outer_dim; i++) {
        for (int k = 0; k < remaining_dim; k++) {
            double max_val = -INFINITY;
            int max_idx = 0;
            for (int j = 0; j < inner_dim; j++) {
                size_t idx = ((size_t)i * (size_t)inner_dim + (size_t)j) * (size_t)remaining_dim + (size_t)k;
                double val = get_value_as_double(input, idx);
                if (isnan(val)) {
                    max_idx = j;
                    break;
                }
                if (j == 0 || val > max_val) {
                    max_val = val;
                    max_idx = j;
                }
            }
            for (int j = 0; j < inner_dim; j++) {
                size_t idx = ((size_t)i * (size_t)inner_dim + (size_t)j) * (size_t)remaining_dim + (size_t)k;
                set_tensor_value_from_float(output, idx, (j == max_idx) ? 1.0 : 0.0);
            }
        }
    }
}

void log_softmax_forward(const Tensor* input, Tensor* output, int axis) {
    int outer_dim = 0, inner_dim = 0, remaining_dim = 0;
    if (!parse_softmax_axes(input, output, &axis, &outer_dim, &inner_dim, &remaining_dim)) return;

    if (remaining_dim == 1 && input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        const float* __restrict in_ptr = (const float*)input->data;
        float* __restrict out_ptr = (float*)output->data;
        if (input->size < 32768 || outer_dim < 2) {
            log_softmax_f32_rows(in_ptr, out_ptr, 0, outer_dim, inner_dim);
        } else {
            int nt = omp_get_max_threads();
            if (nt < 1) nt = 1;
            int chunk = (outer_dim + nt - 1) / nt;
            #pragma omp parallel for schedule(static, 1)
            for (int t = 0; t < nt; ++t) {
                int s = t * chunk;
                if (s < outer_dim) {
                    int e = s + chunk;
                    if (e > outer_dim) e = outer_dim;
                    log_softmax_f32_rows(in_ptr, out_ptr, s, e, inner_dim);
                }
            }
        }
        return;
    }

    #pragma omp parallel for collapse(2) if(input->size >= TENSOR_OMP_THRESHOLD)
    for (int i = 0; i < outer_dim; i++) {
        for (int k = 0; k < remaining_dim; k++) {
            double max_val = -INFINITY;
            int has_nan = 0;
            for (int j = 0; j < inner_dim; j++) {
                size_t idx = ((size_t)i * (size_t)inner_dim + (size_t)j) * (size_t)remaining_dim + (size_t)k;
                double val = get_value_as_double(input, idx);
                if (isnan(val)) {
                    has_nan = 1;
                    break;
                }
                if (val > max_val) max_val = val;
            }
            if (has_nan || max_val == -INFINITY) {
                for (int j = 0; j < inner_dim; j++) {
                    size_t idx = ((size_t)i * (size_t)inner_dim + (size_t)j) * (size_t)remaining_dim + (size_t)k;
                    set_tensor_value_from_float(output, idx, NAN);
                }
                continue;
            }
            double sum_exp = 0.0;
            for (int j = 0; j < inner_dim; j++) {
                size_t idx = ((size_t)i * (size_t)inner_dim + (size_t)j) * (size_t)remaining_dim + (size_t)k;
                sum_exp += exp(get_value_as_double(input, idx) - max_val);
            }
            double log_sum = log(sum_exp);
            for (int j = 0; j < inner_dim; j++) {
                size_t idx = ((size_t)i * (size_t)inner_dim + (size_t)j) * (size_t)remaining_dim + (size_t)k;
                double val = get_value_as_double(input, idx);
                set_tensor_value_from_float(output, idx, (val - max_val) - log_sum);
            }
        }
    }
}

void lp_normalization_forward(const Tensor* input, Tensor* output, int axis, int p) {
    if (p <= 0) return;
    int outer_dim = 0, inner_dim = 0, remaining_dim = 0;
    if (!parse_softmax_axes(input, output, &axis, &outer_dim, &inner_dim, &remaining_dim)) return;

    #pragma omp parallel for collapse(2) if(input->size >= TENSOR_OMP_THRESHOLD)
    for (int i = 0; i < outer_dim; i++) {
        for (int k = 0; k < remaining_dim; k++) {
            double sum_pow = 0.0;
            for (int j = 0; j < inner_dim; j++) {
                size_t idx = ((size_t)i * (size_t)inner_dim + (size_t)j) * (size_t)remaining_dim + (size_t)k;
                sum_pow += pow(fabs(get_value_as_double(input, idx)), p);
            }
            double norm = pow(sum_pow, 1.0 / (double)p);
            for (int j = 0; j < inner_dim; j++) {
                size_t idx = ((size_t)i * (size_t)inner_dim + (size_t)j) * (size_t)remaining_dim + (size_t)k;
                double val = get_value_as_double(input, idx);
                set_tensor_value_from_float(output, idx, norm == 0.0 ? 0.0 : val / norm);
            }
        }
    }
}
