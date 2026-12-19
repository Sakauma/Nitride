#include "tensor_ops_internal.h"

void mean_variance_normalization_forward(const Tensor* input, Tensor* output, ReduceParams* params) {
    if (!input || !output || !params || !input->data || !output->data) return;
    if (input->size != output->size || input->ndim != output->ndim) return;
    if (input->size == 0) return;

    int ndim = input->ndim;
    if (ndim < 0 || ndim > MAX_NDIM) return;
    if (ndim == 0) {
        set_tensor_value_from_float(output, 0, 0.0);
        return;
    }
    if (!params->axes || params->num_axes < 1) return;

    int reduce_mask[MAX_NDIM] = {0};
    for (int i = 0; i < params->num_axes; i++) {
        int ax = params->axes[i];
        if (ax < 0) ax += ndim;
        if (ax < 0 || ax >= ndim) return;
        reduce_mask[ax] = 1;
    }

    int reduce_axes[MAX_NDIM];
    int reduce_ndim = 0;
    int outer_axes[MAX_NDIM];
    int outer_ndim = 0;
    size_t reduce_steps = 1;
    size_t outer_steps = 1;

    for (int d = 0; d < ndim; d++) {
        if (input->shape[d] <= 0) return;
        if (reduce_mask[d]) {
            reduce_axes[reduce_ndim++] = d;
            reduce_steps *= (size_t)input->shape[d];
        } else {
            outer_axes[outer_ndim++] = d;
            outer_steps *= (size_t)input->shape[d];
        }
    }
    if (reduce_steps == 0) return;

    size_t strides[MAX_NDIM];
    strides[ndim - 1] = 1;
    for (int d = ndim - 2; d >= 0; --d) {
        strides[d] = strides[d + 1] * (size_t)input->shape[d + 1];
    }

    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t o = 0; o < outer_steps; o++) {
        size_t base_offset = 0;
        size_t tmp_o = o;
        for (int k = outer_ndim - 1; k >= 0; --k) {
            int ax = outer_axes[k];
            int dim = input->shape[ax];
            size_t coord = tmp_o % (size_t)dim;
            tmp_o /= (size_t)dim;
            base_offset += coord * strides[ax];
        }

        double sum = 0.0;
        for (size_t r = 0; r < reduce_steps; r++) {
            size_t idx = base_offset;
            size_t tmp_r = r;
            for (int k = reduce_ndim - 1; k >= 0; --k) {
                int ax = reduce_axes[k];
                int dim = input->shape[ax];
                size_t coord = tmp_r % (size_t)dim;
                tmp_r /= (size_t)dim;
                idx += coord * strides[ax];
            }
            sum += get_value_as_double(input, idx);
        }
        double mean = sum / (double)reduce_steps;

        double sq_sum = 0.0;
        for (size_t r = 0; r < reduce_steps; r++) {
            size_t idx = base_offset;
            size_t tmp_r = r;
            for (int k = reduce_ndim - 1; k >= 0; --k) {
                int ax = reduce_axes[k];
                int dim = input->shape[ax];
                size_t coord = tmp_r % (size_t)dim;
                tmp_r /= (size_t)dim;
                idx += coord * strides[ax];
            }
            double diff = get_value_as_double(input, idx) - mean;
            sq_sum += diff * diff;
        }
        double denom = sqrt(sq_sum / (double)reduce_steps) + 1e-9;

        for (size_t r = 0; r < reduce_steps; r++) {
            size_t idx = base_offset;
            size_t tmp_r = r;
            for (int k = reduce_ndim - 1; k >= 0; --k) {
                int ax = reduce_axes[k];
                int dim = input->shape[ax];
                size_t coord = tmp_r % (size_t)dim;
                tmp_r /= (size_t)dim;
                idx += coord * strides[ax];
            }
            double x = get_value_as_double(input, idx);
            set_tensor_value_from_float(output, idx, (x - mean) / denom);
        }
    }
}
