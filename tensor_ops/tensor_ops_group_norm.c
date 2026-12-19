#include "tensor_ops_internal.h"

void group_norm_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                        Tensor* output, int num_groups, float epsilon) {
    if (!input || !scale || !B || !output || !input->data || !scale->data || !B->data || !output->data) return;
    if (input->ndim < 2 || num_groups <= 0 || input->size != output->size || input->size == 0) return;

    int N = input->shape[0];
    int C = input->shape[1];

    if (N <= 0 || C <= 0 || C % num_groups != 0) return;
    int channels_per_group = C / num_groups;

    size_t spatial_size = 1;
    for (int i = 2; i < input->ndim; i++) spatial_size *= input->shape[i];

    size_t group_size = channels_per_group * spatial_size;

    #pragma omp parallel for collapse(2)
    for (int n = 0; n < N; n++) {
        for (int g = 0; g < num_groups; g++) {

            int c_start = g * channels_per_group;
            int c_end = c_start + channels_per_group;

            double sum = 0.0;
            for (int c = c_start; c < c_end; c++) {
                size_t offset = (size_t)n * C * spatial_size + (size_t)c * spatial_size;
                for (size_t i = 0; i < spatial_size; i++) {
                    sum += get_value_as_double(input, offset + i);
                }
            }
            double mean = sum / group_size;

            double sum_sq_diff = 0.0;
            for (int c = c_start; c < c_end; c++) {
                size_t offset = (size_t)n * C * spatial_size + (size_t)c * spatial_size;
                for (size_t i = 0; i < spatial_size; i++) {
                    double val = get_value_as_double(input, offset + i);
                    double diff = val - mean;
                    sum_sq_diff += diff * diff;
                }
            }
            double var = sum_sq_diff / group_size;
            double inv_std = 1.0 / sqrt(var + epsilon);

            for (int c = c_start; c < c_end; c++) {
                size_t s_idx = (scale->size == (size_t)C) ? (size_t)c : (size_t)g;
                size_t b_idx = (B->size == (size_t)C) ? (size_t)c : (size_t)g;
                if (s_idx >= scale->size || b_idx >= B->size) continue;
                double s_val = get_value_as_double(scale, s_idx);
                double b_val = get_value_as_double(B, b_idx);

                double A = inv_std * s_val;
                double K = b_val - mean * A;

                size_t offset = (size_t)n * C * spatial_size + (size_t)c * spatial_size;
                for (size_t i = 0; i < spatial_size; i++) {
                    double x = get_value_as_double(input, offset + i);
                    double y = x * A + K;
                    set_tensor_value_from_float(output, offset + i, y);
                }
            }
        }
    }
}
