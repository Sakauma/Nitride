#include "tensor_ops_internal.h"

static inline size_t matmul_batch_base_offset(
    const Tensor* T, const int* y_batch_coords, int y_batch_ndim
) {
    int t_batch_ndim = T->ndim - 2;
    if (t_batch_ndim <= 0) {
        return 0;
    }
    int offset = y_batch_ndim - t_batch_ndim;
    size_t matrix_elems = (size_t)T->shape[T->ndim - 2] * (size_t)T->shape[T->ndim - 1];
    size_t flat_batch = 0;
    size_t stride = 1;
    for (int d = t_batch_ndim - 1; d >= 0; --d) {
        int dim = T->shape[d];
        int coord = (dim == 1) ? 0 : y_batch_coords[d + offset];
        flat_batch += (size_t)coord * stride;
        stride *= (size_t)dim;
    }
    return flat_batch * matrix_elems;
}

void matmul_forward(const Tensor* A, const Tensor* B, Tensor* Y) {
    if (!A || !B || !Y || !A->data || !B->data || !Y->data) return;
    int ndim = Y->ndim;
    if (ndim < 2 || ndim > MAX_NDIM || A->ndim < 2 || B->ndim < 2) return;
    if (A->ndim > ndim || B->ndim > ndim) return;

    int M = Y->shape[ndim - 2];
    int N = Y->shape[ndim - 1];
    int K = A->shape[A->ndim - 1];
    if (M < 0 || N < 0 || K < 0) return;
    if (A->shape[A->ndim - 2] != M || B->shape[B->ndim - 2] != K || B->shape[B->ndim - 1] != N) return;
    if (Y->size == 0 || M == 0 || N == 0) return;

    size_t mn = (size_t)M * (size_t)N;
    size_t batch_count = Y->size / mn;
    int batch_ndim = ndim - 2;

    if (K == 0) {
        int int_out = is_integer_dtype(Y->dtype);
        for (size_t i = 0; i < Y->size; ++i) {
            if (int_out) set_integer_value_wrapped(Y, i, 0ULL);
            else set_tensor_value_from_float(Y, i, 0.0);
        }
        return;
    }

    if (A->dtype == DTYPE_FLOAT32 && B->dtype == DTYPE_FLOAT32 && Y->dtype == DTYPE_FLOAT32) {
        const float* a_ptr = (const float*)A->data;
        const float* b_ptr = (const float*)B->data;
        float* y_ptr = (float*)Y->data;
        size_t total_macs = batch_count * mn * (size_t)K;
        if (batch_count == 1) {
            sgemm_nn_tiled_f32(a_ptr, b_ptr, y_ptr, M, K, N, total_macs >= 65536);
        } else {
            #pragma omp parallel for schedule(static) if(total_macs >= 65536)
            for (size_t b = 0; b < batch_count; ++b) {
                int b_coords[MAX_NDIM] = {0};
                if (batch_ndim > 0) get_coords_from_index(b, b_coords, Y->shape, batch_ndim);
                size_t a_off = matmul_batch_base_offset(A, b_coords, batch_ndim);
                size_t b_off = matmul_batch_base_offset(B, b_coords, batch_ndim);
                sgemm_nn_tiled_f32(a_ptr + a_off, b_ptr + b_off, y_ptr + b * mn, M, K, N, 0);
            }
        }
        return;
    }

    if (A->dtype == DTYPE_FLOAT64 && B->dtype == DTYPE_FLOAT64 && Y->dtype == DTYPE_FLOAT64) {
        const double* a_ptr = (const double*)A->data;
        const double* b_ptr = (const double*)B->data;
        double* y_ptr = (double*)Y->data;
        size_t total_macs = batch_count * mn * (size_t)K;
        if (batch_count == 1) {
            dgemm_nn_tiled_f64(a_ptr, b_ptr, y_ptr, M, K, N, total_macs >= 65536);
        } else {
            #pragma omp parallel for schedule(static) if(total_macs >= 65536)
            for (size_t b = 0; b < batch_count; ++b) {
                int b_coords[MAX_NDIM] = {0};
                if (batch_ndim > 0) get_coords_from_index(b, b_coords, Y->shape, batch_ndim);
                size_t a_off = matmul_batch_base_offset(A, b_coords, batch_ndim);
                size_t b_off = matmul_batch_base_offset(B, b_coords, batch_ndim);
                dgemm_nn_tiled_f64(a_ptr + a_off, b_ptr + b_off, y_ptr + b * mn, M, K, N, 0);
            }
        }
        return;
    }

    int use_integer_path = is_integer_dtype(A->dtype) && is_integer_dtype(B->dtype) && is_integer_dtype(Y->dtype);
    size_t total_macs = Y->size * (size_t)K;
    #pragma omp parallel for schedule(static) if(total_macs >= 32768)
    for (size_t b = 0; b < batch_count; ++b) {
        int b_coords[MAX_NDIM] = {0};
        if (batch_ndim > 0) {
            get_coords_from_index(b, b_coords, Y->shape, batch_ndim);
        }
        size_t a_base = matmul_batch_base_offset(A, b_coords, batch_ndim);
        size_t b_base = matmul_batch_base_offset(B, b_coords, batch_ndim);
        size_t y_base = b * mn;

        for (int m = 0; m < M; ++m) {
            size_t a_row = a_base + (size_t)m * (size_t)K;
            for (int n = 0; n < N; ++n) {
                if (use_integer_path) {
                    uint64_t integer_sum = 0;
                    for (int k = 0; k < K; ++k) {
                        uint64_t val_a = get_integer_value_as_uint64(A, a_row + (size_t)k);
                        uint64_t val_b = get_integer_value_as_uint64(B, b_base + (size_t)k * (size_t)N + (size_t)n);
                        integer_sum += val_a * val_b;
                    }
                    set_integer_value_wrapped(Y, y_base + (size_t)m * (size_t)N + (size_t)n, integer_sum);
                } else {
                    double sum = 0.0;
                    for (int k = 0; k < K; ++k) {
                        double val_a = get_value_as_double(A, a_row + (size_t)k);
                        double val_b = get_value_as_double(B, b_base + (size_t)k * (size_t)N + (size_t)n);
                        sum += val_a * val_b;
                    }
                    set_tensor_value_from_float(Y, y_base + (size_t)m * (size_t)N + (size_t)n, sum);
                }
            }
        }
    }
}
