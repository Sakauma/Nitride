#include "tensor_ops_internal.h"

void global_average_pool_forward(const Tensor* input, Tensor* output) {
    if (!input || !output) return;
    int ndim = input->ndim;
    if (ndim < 2) return;

    size_t outer_size = (size_t)input->shape[0] * (size_t)input->shape[1];
    size_t spatial_size = 1;
    for (int i = 2; i < ndim; i++) spatial_size *= input->shape[i];

    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32 && spatial_size > 0) {
        const float* __restrict px = (const float*)input->data;
        float* __restrict py = (float*)output->data;
        float inv_s = 1.0f / (float)spatial_size;
        _Pragma("omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)")
        for (size_t n = 0; n < outer_size; n++) {
            const float* __restrict row = px + n * spatial_size;
            float sum = 0.0f;
            for (size_t i = 0; i < spatial_size; i++) sum += row[i];
            py[n] = sum * inv_s;
        }
        return;
    }

    _Pragma("omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)")
    for (size_t n = 0; n < outer_size; n++) {
        double sum = 0.0;
        size_t offset = n * spatial_size;
        for (size_t i = 0; i < spatial_size; i++) {
            sum += get_value_as_double(input, offset + i);
        }
        set_tensor_value_from_float(output, n, sum / spatial_size);
    }
}

void global_max_pool_forward(const Tensor* input, Tensor* output) {
    if (!input || !output) return;
    int ndim = input->ndim;
    if (ndim < 2) return;

    size_t outer_size = (size_t)input->shape[0] * (size_t)input->shape[1];
    size_t spatial_size = 1;
    for (int i = 2; i < ndim; i++) spatial_size *= input->shape[i];

    _Pragma("omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)")
    for (size_t n = 0; n < outer_size; n++) {
        double max_val = -INFINITY;
        size_t offset = n * spatial_size;
        for (size_t i = 0; i < spatial_size; i++) {
            double val = get_value_as_double(input, offset + i);
            if (isnan(val)) { max_val = NAN; break; }
            if (val > max_val) max_val = val;
        }
        set_tensor_value_from_float(output, n, max_val);
    }
}

void global_lp_pool_forward(const Tensor* input, Tensor* output, int p) {
    if (!input || !output) return;
    int ndim = input->ndim;
    if (ndim < 2) return;

    size_t outer_size = (size_t)input->shape[0] * (size_t)input->shape[1];
    size_t spatial_size = 1;
    for (int i = 2; i < ndim; i++) spatial_size *= input->shape[i];

    _Pragma("omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)")
    for (size_t n = 0; n < outer_size; n++) {
        double sum_pow = 0.0;
        size_t offset = n * spatial_size;
        for (size_t i = 0; i < spatial_size; i++) {
            double val = get_value_as_double(input, offset + i);
            sum_pow += pow(fabs(val), p);
        }

        double res = pow(sum_pow, 1.0 / p);
        set_tensor_value_from_float(output, n, res);
    }
}
