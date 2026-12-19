#include "tensor_ops_internal.h"

static inline double gemm_read_bias(const Tensor* C, int M, int N, int m, int n) {
    if (!C || !C->data || C->size == 0) return 0.0;
    if (C->size == 1) return get_value_as_double(C, 0);
    if (C->ndim == 1) {
        if (C->shape[0] == N) return get_value_as_double(C, (size_t)n);
        if (C->shape[0] == M) return get_value_as_double(C, (size_t)m);
        return 0.0;
    }
    int H = C->shape[C->ndim - 2];
    int W = C->shape[C->ndim - 1];
    int idx_h = (H == 1) ? 0 : m;
    int idx_w = (W == 1) ? 0 : n;
    if (idx_h >= 0 && idx_h < H && idx_w >= 0 && idx_w < W) {
        return get_value_as_double(C, (size_t)idx_h * (size_t)W + (size_t)idx_w);
    }
    return 0.0;
}

void gemm_forward(const Tensor* A, const Tensor* B, const Tensor* C, Tensor* Y,
                  float alpha, float beta, int transA, int transB) {
    if (!A || !B || !Y || !A->data || !B->data || !Y->data) return;
    if (A->ndim != 2 || B->ndim != 2 || Y->ndim != 2) return;

    int M = (transA == 0) ? A->shape[0] : A->shape[1];
    int K = (transA == 0) ? A->shape[1] : A->shape[0];
    int K_b = (transB == 0) ? B->shape[0] : B->shape[1];
    int N = (transB == 0) ? B->shape[1] : B->shape[0];
    if (M < 0 || N < 0 || K < 0 || K != K_b) return;
    if (Y->shape[0] != M || Y->shape[1] != N) return;
    if (M == 0 || N == 0) return;

    int use_bias = (beta != 0.0f && C != NULL && C->data != NULL && C->size > 0);
    size_t total_macs = (size_t)M * (size_t)N * (size_t)(K > 0 ? K : 1);

    if (A->dtype == DTYPE_FLOAT32 && B->dtype == DTYPE_FLOAT32 && Y->dtype == DTYPE_FLOAT32) {
        const float* __restrict pa = (const float*)A->data;
        const float* __restrict pb = (const float*)B->data;
        float* __restrict py = (float*)Y->data;

        if (transA == 0 && transB == 0) {
            sgemm_nn_tiled_f32(pa, pb, py, M, K, N, total_macs >= 65536);
            if (!use_bias && alpha == 1.0f) return;
            int row_bias_f32 = (use_bias && C->dtype == DTYPE_FLOAT32 &&
                ((C->ndim == 1 && C->shape[0] == N) || (C->ndim == 2 && C->shape[0] == 1 && C->shape[1] == N)));
            const float* __restrict pc = row_bias_f32 ? (const float*)C->data : NULL;
            #pragma omp parallel for schedule(static) if((size_t)M * (size_t)N >= TENSOR_OMP_THRESHOLD)
            for (int m = 0; m < M; m++) {
                float* __restrict y_row = py + (size_t)m * (size_t)N;
                if (!use_bias) {
                    for (int n = 0; n < N; n++) y_row[n] *= alpha;
                } else if (row_bias_f32) {
                    for (int n = 0; n < N; n++) y_row[n] = alpha * y_row[n] + beta * pc[n];
                } else {
                    for (int n = 0; n < N; n++) {
                        y_row[n] = (float)((double)alpha * (double)y_row[n] + (double)beta * gemm_read_bias(C, M, N, m, n));
                    }
                }
            }
            return;
        }

        #pragma omp parallel for schedule(static) if(total_macs >= 32768)
        for (int m = 0; m < M; m++) {
            for (int n0 = 0; n0 < N; n0 += 32) {
                int bw = (n0 + 32 < N) ? 32 : (N - n0);
                float acc[32] = {0.0f};
                if (transB == 0) {
                    for (int k = 0; k < K; k++) {
                        float a_val = pa[(size_t)k * (size_t)M + (size_t)m];
                        const float* __restrict b_row = pb + (size_t)k * (size_t)N + (size_t)n0;
                        for (int nn = 0; nn < bw; nn++) acc[nn] += a_val * b_row[nn];
                    }
                } else if (transA == 0) {
                    const float* __restrict a_row = pa + (size_t)m * (size_t)K;
                    for (int nn = 0; nn < bw; nn++) {
                        const float* __restrict b_row = pb + (size_t)(n0 + nn) * (size_t)K;
                        float sum = 0.0f;
                        for (int k = 0; k < K; k++) sum += a_row[k] * b_row[k];
                        acc[nn] = sum;
                    }
                } else {
                    for (int nn = 0; nn < bw; nn++) {
                        const float* __restrict b_row = pb + (size_t)(n0 + nn) * (size_t)K;
                        float sum = 0.0f;
                        for (int k = 0; k < K; k++) sum += pa[(size_t)k * (size_t)M + (size_t)m] * b_row[k];
                        acc[nn] = sum;
                    }
                }
                float* __restrict y_row = py + (size_t)m * (size_t)N + (size_t)n0;
                for (int nn = 0; nn < bw; nn++) {
                    double res = (double)alpha * (double)acc[nn];
                    if (use_bias) res += (double)beta * gemm_read_bias(C, M, N, m, n0 + nn);
                    y_row[nn] = (float)res;
                }
            }
        }
        return;
    }

    #pragma omp parallel for collapse(2) if(total_macs >= 32768)
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double sum = 0.0;
            for (int k = 0; k < K; k++) {
                size_t idx_a = (transA == 0) ? ((size_t)m * (size_t)A->shape[1] + (size_t)k)
                                             : ((size_t)k * (size_t)A->shape[1] + (size_t)m);
                size_t idx_b = (transB == 0) ? ((size_t)k * (size_t)B->shape[1] + (size_t)n)
                                             : ((size_t)n * (size_t)B->shape[1] + (size_t)k);
                sum += get_value_as_double(A, idx_a) * get_value_as_double(B, idx_b);
            }
            double res = (double)alpha * sum;
            if (use_bias) {
                res += (double)beta * gemm_read_bias(C, M, N, m, n);
            }
            set_tensor_value_from_float(Y, (size_t)m * (size_t)N + (size_t)n, res);
        }
    }
}

static inline size_t quant_param_index(
    const Tensor* P, size_t full_idx, size_t full_size, int outer_coord, int outer_dim
) {
    if (!P || P->size <= 1) return 0;
    if (P->size == full_size) return full_idx;
    if (outer_dim > 0 && P->size == (size_t)outer_dim) return (size_t)outer_coord;
    return full_idx % P->size;
}

static inline size_t quant_batch_base_offset(
    const Tensor* T, const int* y_coords, int y_ndim
) {
    int t_batch_ndim = T->ndim - 2;
    if (t_batch_ndim <= 0) return 0;
    int offset = y_ndim - T->ndim;
    size_t mat_size = (size_t)T->shape[T->ndim - 2] * (size_t)T->shape[T->ndim - 1];
    size_t batch_idx = 0;
    size_t stride = 1;
    for (int d = t_batch_ndim - 1; d >= 0; --d) {
        int val = (T->shape[d] == 1) ? 0 : y_coords[d + offset];
        batch_idx += (size_t)val * stride;
        stride *= (size_t)T->shape[d];
    }
    return batch_idx * mat_size;
}

void matmul_integer_forward(const Tensor* A, const Tensor* B,
                            const Tensor* AZeroPoint, const Tensor* BZeroPoint,
                            Tensor* Y) {
    if (!A || !B || !Y || !A->data || !B->data || !Y->data) return;
    int ndim = Y->ndim;
    if (ndim > MAX_NDIM || ndim < 2 || A->ndim < 2 || B->ndim < 2) return;

    int M = Y->shape[ndim - 2];
    int N = Y->shape[ndim - 1];
    int K = A->shape[A->ndim - 1];
    if (M < 0 || N < 0 || K < 0 || B->shape[B->ndim - 2] != K || Y->size == 0) return;

    #pragma omp parallel for if(Y->size * (size_t)(K > 0 ? K : 1) >= 32768)
    for (size_t i = 0; i < Y->size; i++) {
        int coords[MAX_NDIM] = {0};
        get_coords_from_index(i, coords, Y->shape, ndim);
        int m = coords[ndim - 2];
        int n = coords[ndim - 1];
        size_t a_base = quant_batch_base_offset(A, coords, ndim) + (size_t)m * (size_t)K;
        size_t b_base = quant_batch_base_offset(B, coords, ndim);

        int64_t sum = 0;
        for (int k = 0; k < K; k++) {
            size_t idx_a = a_base + (size_t)k;
            size_t idx_b = b_base + (size_t)k * (size_t)N + (size_t)n;
            int64_t a_val = get_value_as_int64(A, idx_a);
            int64_t b_val = get_value_as_int64(B, idx_b);
            int64_t a_zp = (AZeroPoint && AZeroPoint->data && AZeroPoint->size > 0)
                ? get_value_as_int64(AZeroPoint, quant_param_index(AZeroPoint, idx_a, A->size, m, M))
                : 0;
            int64_t b_zp = (BZeroPoint && BZeroPoint->data && BZeroPoint->size > 0)
                ? get_value_as_int64(BZeroPoint, quant_param_index(BZeroPoint, idx_b, B->size, n, N))
                : 0;
            sum += (a_val - a_zp) * (b_val - b_zp);
        }

        if (Y->dtype == DTYPE_INT32) {
            ((int32_t*)Y->data)[i] = (int32_t)sum;
        } else {
            set_tensor_value_from_int(Y, i, sum);
        }
    }
}

void qlinear_matmul_forward(const Tensor* A, const Tensor* AScale, const Tensor* AZeroPoint,
                            const Tensor* B, const Tensor* BScale, const Tensor* BZeroPoint,
                            const Tensor* YScale, const Tensor* YZeroPoint, Tensor* Y) {
    if (!A || !AScale || !AZeroPoint || !B || !BScale || !BZeroPoint || !YScale || !YZeroPoint || !Y) return;
    if (!A->data || !AScale->data || !AZeroPoint->data || !B->data || !BScale->data ||
        !BZeroPoint->data || !YScale->data || !YZeroPoint->data || !Y->data) return;
    int ndim = Y->ndim;
    if (ndim > MAX_NDIM || ndim < 2 || A->ndim < 2 || B->ndim < 2) return;

    int M = Y->shape[ndim - 2];
    int N = Y->shape[ndim - 1];
    int K = A->shape[A->ndim - 1];
    if (M < 0 || N < 0 || K < 0 || B->shape[B->ndim - 2] != K || Y->size == 0) return;

    #pragma omp parallel for if(Y->size * (size_t)(K > 0 ? K : 1) >= 32768)
    for (size_t i = 0; i < Y->size; i++) {
        int coords[MAX_NDIM] = {0};
        get_coords_from_index(i, coords, Y->shape, ndim);
        int m = coords[ndim - 2];
        int n = coords[ndim - 1];
        size_t a_base = quant_batch_base_offset(A, coords, ndim) + (size_t)m * (size_t)K;
        size_t b_base = quant_batch_base_offset(B, coords, ndim);

        double acc = 0.0;
        for (int k = 0; k < K; k++) {
            size_t idx_a = a_base + (size_t)k;
            size_t idx_b = b_base + (size_t)k * (size_t)N + (size_t)n;
            size_t a_zp_idx = quant_param_index(AZeroPoint, idx_a, A->size, m, M);
            size_t a_sc_idx = quant_param_index(AScale, idx_a, A->size, m, M);
            size_t b_zp_idx = quant_param_index(BZeroPoint, idx_b, B->size, n, N);
            size_t b_sc_idx = quant_param_index(BScale, idx_b, B->size, n, N);
            double a_real = (get_value_as_double(A, idx_a) - get_value_as_double(AZeroPoint, a_zp_idx))
                          * get_value_as_double(AScale, a_sc_idx);
            double b_real = (get_value_as_double(B, idx_b) - get_value_as_double(BZeroPoint, b_zp_idx))
                          * get_value_as_double(BScale, b_sc_idx);
            acc += a_real * b_real;
        }

        double y_scale = get_value_as_double(YScale, quant_param_index(YScale, i, Y->size, m, M));
        double y_zp = get_value_as_double(YZeroPoint, quant_param_index(YZeroPoint, i, Y->size, m, M));
        double q = (y_scale != 0.0) ? nearbyint(acc / y_scale + y_zp) : y_zp;
        set_tensor_value_from_float(Y, i, q);
    }
}
