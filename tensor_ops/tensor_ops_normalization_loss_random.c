#include "tensor_ops_internal.h"

void batch_norm_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                        const Tensor* mean, const Tensor* var, Tensor* output, float epsilon) {
    if (!input || !scale || !B || !mean || !var || !output) return;
    if (!input->data || !scale->data || !B->data || !mean->data || !var->data || !output->data) return;
    if (input->ndim < 2 || input->size != output->size) return;
    if (input->size == 0) return;

    int N = input->shape[0];
    int C = input->shape[1];
    if (N <= 0 || C <= 0) return;
    if (scale->size < (size_t)C || B->size < (size_t)C || mean->size < (size_t)C || var->size < (size_t)C) return;

    size_t spatial_size = 1;
    for (int i = 2; i < input->ndim; i++) spatial_size *= (size_t)input->shape[i];
    if (spatial_size == 0) return;

    double stack_a[256];
    double stack_k[256];
    double* A_table = (C <= 256) ? stack_a : (double*)malloc((size_t)C * sizeof(double));
    double* K_table = (C <= 256) ? stack_k : (double*)malloc((size_t)C * sizeof(double));
    if (!A_table || !K_table) {
        if (A_table != stack_a) free(A_table);
        if (K_table != stack_k) free(K_table);
        return;
    }

    for (int c = 0; c < C; c++) {
        double s = get_value_as_double(scale, (size_t)c);
        double b = get_value_as_double(B, (size_t)c);
        double m = get_value_as_double(mean, (size_t)c);
        double v = get_value_as_double(var, (size_t)c);
        double inv_std = 1.0 / sqrt(v + (double)epsilon);
        A_table[c] = s * inv_std;
        K_table[c] = b - m * A_table[c];
    }

    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        const float* __restrict px = (const float*)input->data;
        float* __restrict py = (float*)output->data;
        #pragma omp parallel for collapse(2) if(input->size >= TENSOR_OMP_THRESHOLD)
        for (int n = 0; n < N; n++) {
            for (int c = 0; c < C; c++) {
                float a_val = (float)A_table[c];
                float k_val = (float)K_table[c];
                size_t offset = ((size_t)n * (size_t)C + (size_t)c) * spatial_size;
                const float* __restrict src = px + offset;
                float* __restrict dst = py + offset;
                for (size_t i = 0; i < spatial_size; i++) {
                    dst[i] = src[i] * a_val + k_val;
                }
            }
        }
    } else {
        #pragma omp parallel for collapse(2) if(input->size >= TENSOR_OMP_THRESHOLD)
        for (int n = 0; n < N; n++) {
            for (int c = 0; c < C; c++) {
                double A_val = A_table[c];
                double K_val = K_table[c];
                size_t offset = ((size_t)n * (size_t)C + (size_t)c) * spatial_size;
                for (size_t i = 0; i < spatial_size; i++) {
                    double x = get_value_as_double(input, offset + i);
                    set_tensor_value_from_float(output, offset + i, x * A_val + K_val);
                }
            }
        }
    }

    if (A_table != stack_a) free(A_table);
    if (K_table != stack_k) free(K_table);
}

void batch_norm_training_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                                 const Tensor* mean, const Tensor* var,
                                 Tensor* output, Tensor* running_mean, Tensor* running_var,
                                 float epsilon, float momentum) {
    if (!input || !scale || !B || !mean || !var || !output || !running_mean || !running_var) return;
    if (!input->data || !scale->data || !B->data || !mean->data || !var->data ||
        !output->data || !running_mean->data || !running_var->data) return;
    if (input->ndim < 2 || input->size != output->size) return;

    int N = input->shape[0];
    int C = input->shape[1];
    size_t spatial_size = 1;
    for (int i = 2; i < input->ndim; i++) spatial_size *= (size_t)input->shape[i];
    size_t sample_count = (size_t)N * spatial_size;
    if (N <= 0 || C <= 0 || sample_count == 0) return;

    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (int c = 0; c < C; c++) {
        double sum = 0.0;
        double sumsq = 0.0;
        for (int n = 0; n < N; n++) {
            size_t base = ((size_t)n * (size_t)C + (size_t)c) * spatial_size;
            for (size_t s = 0; s < spatial_size; s++) {
                double x = get_value_as_double(input, base + s);
                sum += x;
                sumsq += x * x;
            }
        }

        double saved_mean = sum / (double)sample_count;
        double saved_var = sumsq / (double)sample_count - saved_mean * saved_mean;
        if (saved_var < 0.0 && saved_var > -1e-12) saved_var = 0.0;

        double old_mean = get_value_as_double(mean, (size_t)c);
        double old_var = get_value_as_double(var, (size_t)c);
        double updated_mean = old_mean * (double)momentum + saved_mean * (1.0 - (double)momentum);
        double updated_var = old_var * (double)momentum + saved_var * (1.0 - (double)momentum);
        set_tensor_value_from_float(running_mean, (size_t)c, updated_mean);
        set_tensor_value_from_float(running_var, (size_t)c, updated_var);

        double s_val = get_value_as_double(scale, (size_t)c);
        double b_val = get_value_as_double(B, (size_t)c);
        double inv_std = 1.0 / sqrt(saved_var + (double)epsilon);
        for (int n = 0; n < N; n++) {
            size_t base = ((size_t)n * (size_t)C + (size_t)c) * spatial_size;
            for (size_t idx = 0; idx < spatial_size; idx++) {
                double x = get_value_as_double(input, base + idx);
                set_tensor_value_from_float(output, base + idx, s_val * (x - saved_mean) * inv_std + b_val);
            }
        }
    }
}

void instance_norm_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                           Tensor* output, float epsilon) {
    if (!input || !scale || !B || !output || !input->data || !scale->data || !B->data || !output->data) return;
    if (input->ndim < 2 || input->size != output->size || input->size == 0) return;

    int N = input->shape[0];
    int C = input->shape[1];
    if (N <= 0 || C <= 0 || scale->size < (size_t)C || B->size < (size_t)C) return;
    size_t spatial_size = 1;
    for (int i = 2; i < input->ndim; i++) spatial_size *= (size_t)input->shape[i];
    if (spatial_size == 0) return;

    #pragma omp parallel for collapse(2) if(input->size >= TENSOR_OMP_THRESHOLD)
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            size_t offset = ((size_t)n * (size_t)C + (size_t)c) * spatial_size;
            double sum = 0.0;
            for (size_t i = 0; i < spatial_size; i++) {
                sum += get_value_as_double(input, offset + i);
            }
            double mean = sum / (double)spatial_size;

            double sum_sq_diff = 0.0;
            for (size_t i = 0; i < spatial_size; i++) {
                double diff = get_value_as_double(input, offset + i) - mean;
                sum_sq_diff += diff * diff;
            }
            double inv_std = 1.0 / sqrt(sum_sq_diff / (double)spatial_size + (double)epsilon);
            double s = get_value_as_double(scale, (size_t)c);
            double b = get_value_as_double(B, (size_t)c);

            for (size_t i = 0; i < spatial_size; i++) {
                double x = get_value_as_double(input, offset + i);
                set_tensor_value_from_float(output, offset + i, (x - mean) * inv_std * s + b);
            }
        }
    }
}

void layer_norm_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                        Tensor* output, int axis, float epsilon) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->size == 0) return;

    int ndim = input->ndim;
    if (axis < 0) axis += ndim;
    if (axis < 0 || axis >= ndim) return;

    size_t norm_dim = 1;
    for (int i = axis; i < ndim; i++) norm_dim *= (size_t)input->shape[i];
    size_t outer_size = 1;
    for (int i = 0; i < axis; i++) outer_size *= (size_t)input->shape[i];
    if (norm_dim == 0) return;

    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < outer_size; i++) {
        size_t offset = i * norm_dim;
        double sum = 0.0;
        for (size_t j = 0; j < norm_dim; j++) {
            sum += get_value_as_double(input, offset + j);
        }
        double mean = sum / (double)norm_dim;

        double sum_sq_diff = 0.0;
        for (size_t j = 0; j < norm_dim; j++) {
            double diff = get_value_as_double(input, offset + j) - mean;
            sum_sq_diff += diff * diff;
        }
        double inv_std = 1.0 / sqrt(sum_sq_diff / (double)norm_dim + (double)epsilon);

        for (size_t j = 0; j < norm_dim; j++) {
            double x = get_value_as_double(input, offset + j);
            double s = (scale && scale->data && j < scale->size) ? get_value_as_double(scale, j) : 1.0;
            double b = (B && B->data && j < B->size) ? get_value_as_double(B, j) : 0.0;
            set_tensor_value_from_float(output, offset + j, (x - mean) * inv_std * s + b);
        }
    }
}

void layer_norm_multi_output_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                                     Tensor* output, Tensor* mean_output, Tensor* inv_std_output,
                                     int axis, float epsilon) {
    if (!input || !output || !mean_output || !inv_std_output) return;
    if (!input->data || !output->data || !mean_output->data || !inv_std_output->data) return;
    if (input->size == 0) return;

    int ndim = input->ndim;
    if (axis < 0) axis += ndim;
    if (axis < 0 || axis >= ndim) return;

    size_t norm_dim = 1;
    for (int i = axis; i < ndim; i++) norm_dim *= (size_t)input->shape[i];
    size_t outer_size = 1;
    for (int i = 0; i < axis; i++) outer_size *= (size_t)input->shape[i];
    if (norm_dim == 0) return;

    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t row = 0; row < outer_size; row++) {
        size_t offset = row * norm_dim;
        double sum = 0.0;
        for (size_t col = 0; col < norm_dim; col++) {
            sum += get_value_as_double(input, offset + col);
        }
        double mean = sum / (double)norm_dim;

        double sum_sq_diff = 0.0;
        for (size_t col = 0; col < norm_dim; col++) {
            double diff = get_value_as_double(input, offset + col) - mean;
            sum_sq_diff += diff * diff;
        }
        double inv_std = 1.0 / sqrt(sum_sq_diff / (double)norm_dim + (double)epsilon);

        set_tensor_value_from_float(mean_output, row, mean);
        set_tensor_value_from_float(inv_std_output, row, inv_std);

        for (size_t col = 0; col < norm_dim; col++) {
            double x = get_value_as_double(input, offset + col);
            double s = (scale && scale->data && col < scale->size) ? get_value_as_double(scale, col) : 1.0;
            double b = (B && B->data && col < B->size) ? get_value_as_double(B, col) : 0.0;
            set_tensor_value_from_float(output, offset + col, (x - mean) * inv_std * s + b);
        }
    }
}
