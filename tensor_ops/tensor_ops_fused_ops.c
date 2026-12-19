#include "internal/fast_math.h"

TENSOR_TARGET_CLONES
static void swiglu_f32_fast(const float* __restrict pa, const float* __restrict pb, float* __restrict py, size_t n, float alpha) {
    #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n; ++i) {
        py[i] = fast_swishf_ieee(pa[i], alpha) * pb[i];
    }
}

TENSOR_TARGET_CLONES
static void clamp_relu_f32_inplace(float* __restrict py, size_t n) {
    #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n; ++i) {
        float v = py[i];
        py[i] = isnan(v) ? NAN : (v > 0.0f ? v : 0.0f);
    }
}

static void clamp_relu_generic_inplace(Tensor* Y) {
    if (!Y || !Y->data || Y->size == 0) return;
    if (Y->dtype == DTYPE_FLOAT32) {
        clamp_relu_f32_inplace((float*)Y->data, Y->size);
        return;
    }
    #pragma omp parallel for if(Y->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < Y->size; ++i) {
        double v = get_value_as_double(Y, i);
        set_tensor_value_from_float(Y, i, isnan(v) ? NAN : (v > 0.0 ? v : 0.0));
    }
}

void conv2d_relu_forward(const Tensor* X, const Tensor* W, const Tensor* B, Tensor* Y, ConvParams* params) {
    if (!X || !W || !Y || !params || !X->data || !W->data || !Y->data) return;
    conv2d_forward(X, W, B, Y, params);
    clamp_relu_generic_inplace(Y);
}

void gemm_relu_forward(const Tensor* A, const Tensor* B, const Tensor* C, Tensor* Y,
                       float alpha, float beta, int transA, int transB) {
    if (!A || !B || !Y || !A->data || !B->data || !Y->data) return;
    gemm_forward(A, B, C, Y, alpha, beta, transA, transB);
    clamp_relu_generic_inplace(Y);
}

TENSOR_TARGET_CLONES
static void add_rms_norm_f32_fast(
    const float* __restrict pa, const float* __restrict pb, const float* __restrict psc,
    float* __restrict psum, float* __restrict pnorm,
    size_t outer, size_t norm_size, float eps
) {
    #pragma omp parallel for if(outer * norm_size >= TENSOR_OMP_THRESHOLD)
    for (size_t r = 0; r < outer; ++r) {
        size_t base = r * norm_size;
        float sq = 0.0f;
        if (psum) {
            for (size_t i = 0; i < norm_size; ++i) {
                float s = pa[base + i] + pb[base + i];
                psum[base + i] = s;
                sq += s * s;
            }
            float inv = 1.0f / sqrtf(sq / (float)norm_size + eps);
            for (size_t i = 0; i < norm_size; ++i) {
                pnorm[base + i] = psum[base + i] * inv * psc[i];
            }
        } else {
            for (size_t i = 0; i < norm_size; ++i) {
                float s = pa[base + i] + pb[base + i];
                sq += s * s;
            }
            float inv = 1.0f / sqrtf(sq / (float)norm_size + eps);
            for (size_t i = 0; i < norm_size; ++i) {
                pnorm[base + i] = (pa[base + i] + pb[base + i]) * inv * psc[i];
            }
        }
    }
}

void add_rms_norm_forward(const Tensor* A, const Tensor* B, const Tensor* scale,
                          Tensor* sum_out, Tensor* norm_out, int axis, float epsilon) {
    if (!A || !B || !scale || !norm_out || !A->data || !B->data || !scale->data || !norm_out->data) return;
    if (A->size != B->size || A->size != norm_out->size || A->size == 0) return;
    int ax = axis < 0 ? (axis + A->ndim) : axis;
    if (ax < 0 || ax >= A->ndim) return;
    size_t outer = 1, norm_size = 1;
    for (int i = 0; i < ax; ++i) outer *= (size_t)A->shape[i];
    for (int i = ax; i < A->ndim; ++i) norm_size *= (size_t)A->shape[i];
    if (norm_size == 0 || scale->size < norm_size) return;

    int write_sum = (sum_out && sum_out->data && sum_out->size == A->size) ? 1 : 0;
    if (A->dtype == DTYPE_FLOAT32 && B->dtype == DTYPE_FLOAT32 && scale->dtype == DTYPE_FLOAT32
        && norm_out->dtype == DTYPE_FLOAT32 && (!write_sum || sum_out->dtype == DTYPE_FLOAT32)) {
        add_rms_norm_f32_fast(
            (const float*)A->data, (const float*)B->data, (const float*)scale->data,
            write_sum ? (float*)sum_out->data : NULL, (float*)norm_out->data,
            outer, norm_size, epsilon
        );
        return;
    }

    #pragma omp parallel for if(A->size >= TENSOR_OMP_THRESHOLD)
    for (size_t r = 0; r < outer; ++r) {
        size_t base = r * norm_size;
        double sq = 0.0;
        for (size_t i = 0; i < norm_size; ++i) {
            double s = get_value_as_double(A, base + i) + get_value_as_double(B, base + i);
            if (write_sum) set_tensor_value_from_float(sum_out, base + i, s);
            sq += s * s;
        }
        double inv = 1.0 / sqrt(sq / (double)norm_size + (double)epsilon);
        for (size_t i = 0; i < norm_size; ++i) {
            double s = write_sum ? get_value_as_double(sum_out, base + i)
                                 : (get_value_as_double(A, base + i) + get_value_as_double(B, base + i));
            set_tensor_value_from_float(norm_out, base + i, s * inv * get_value_as_double(scale, i));
        }
    }
}

TENSOR_TARGET_CLONES
static void add_layer_norm_f32_fast(
    const float* __restrict pa, const float* __restrict pb,
    const float* __restrict psc, const float* __restrict pbi,
    float* __restrict psum, float* __restrict pnorm,
    size_t outer, size_t norm_size, float eps
) {
    #pragma omp parallel for if(outer * norm_size >= TENSOR_OMP_THRESHOLD)
    for (size_t r = 0; r < outer; ++r) {
        size_t base = r * norm_size;
        float mean = 0.0f;
        if (psum) {
            for (size_t i = 0; i < norm_size; ++i) {
                float s = pa[base + i] + pb[base + i];
                psum[base + i] = s;
                mean += s;
            }
            mean /= (float)norm_size;
            float sq = 0.0f;
            for (size_t i = 0; i < norm_size; ++i) {
                float d = psum[base + i] - mean;
                sq += d * d;
            }
            float inv = 1.0f / sqrtf(sq / (float)norm_size + eps);
            for (size_t i = 0; i < norm_size; ++i) {
                float bi = pbi ? pbi[i] : 0.0f;
                pnorm[base + i] = (psum[base + i] - mean) * inv * psc[i] + bi;
            }
        } else {
            for (size_t i = 0; i < norm_size; ++i) mean += (pa[base + i] + pb[base + i]);
            mean /= (float)norm_size;
            float sq = 0.0f;
            for (size_t i = 0; i < norm_size; ++i) {
                float d = (pa[base + i] + pb[base + i]) - mean;
                sq += d * d;
            }
            float inv = 1.0f / sqrtf(sq / (float)norm_size + eps);
            for (size_t i = 0; i < norm_size; ++i) {
                float bi = pbi ? pbi[i] : 0.0f;
                pnorm[base + i] = ((pa[base + i] + pb[base + i]) - mean) * inv * psc[i] + bi;
            }
        }
    }
}

void add_layer_norm_forward(const Tensor* A, const Tensor* B, const Tensor* scale, const Tensor* bias,
                            Tensor* sum_out, Tensor* norm_out, int axis, float epsilon) {
    if (!A || !B || !scale || !norm_out || !A->data || !B->data || !scale->data || !norm_out->data) return;
    if (A->size != B->size || A->size != norm_out->size || A->size == 0) return;
    int ax = axis < 0 ? (axis + A->ndim) : axis;
    if (ax < 0 || ax >= A->ndim) return;
    size_t outer = 1, norm_size = 1;
    for (int i = 0; i < ax; ++i) outer *= (size_t)A->shape[i];
    for (int i = ax; i < A->ndim; ++i) norm_size *= (size_t)A->shape[i];
    if (norm_size == 0 || scale->size < norm_size) return;

    int has_b = (bias && bias->data && bias->size >= norm_size) ? 1 : 0;
    int write_sum = (sum_out && sum_out->data && sum_out->size == A->size) ? 1 : 0;
    if (A->dtype == DTYPE_FLOAT32 && B->dtype == DTYPE_FLOAT32 && scale->dtype == DTYPE_FLOAT32
        && (!has_b || bias->dtype == DTYPE_FLOAT32)
        && norm_out->dtype == DTYPE_FLOAT32 && (!write_sum || sum_out->dtype == DTYPE_FLOAT32)) {
        add_layer_norm_f32_fast(
            (const float*)A->data, (const float*)B->data,
            (const float*)scale->data, has_b ? (const float*)bias->data : NULL,
            write_sum ? (float*)sum_out->data : NULL, (float*)norm_out->data,
            outer, norm_size, epsilon
        );
        return;
    }

    #pragma omp parallel for if(A->size >= TENSOR_OMP_THRESHOLD)
    for (size_t r = 0; r < outer; ++r) {
        size_t base = r * norm_size;
        double mean = 0.0;
        for (size_t i = 0; i < norm_size; ++i) {
            double s = get_value_as_double(A, base + i) + get_value_as_double(B, base + i);
            if (write_sum) set_tensor_value_from_float(sum_out, base + i, s);
            mean += s;
        }
        mean /= (double)norm_size;
        double sq = 0.0;
        for (size_t i = 0; i < norm_size; ++i) {
            double s = write_sum ? get_value_as_double(sum_out, base + i)
                                 : (get_value_as_double(A, base + i) + get_value_as_double(B, base + i));
            double d = s - mean;
            sq += d * d;
        }
        double inv = 1.0 / sqrt(sq / (double)norm_size + (double)epsilon);
        for (size_t i = 0; i < norm_size; ++i) {
            double s = write_sum ? get_value_as_double(sum_out, base + i)
                                 : (get_value_as_double(A, base + i) + get_value_as_double(B, base + i));
            double bi = has_b ? get_value_as_double(bias, i) : 0.0;
            set_tensor_value_from_float(norm_out, base + i, (s - mean) * inv * get_value_as_double(scale, i) + bi);
        }
    }
}

void split_last_dim_forward(const Tensor* input, Tensor** outputs, const int* split_sizes, int num_outputs) {
    if (!input || !input->data || !outputs || !split_sizes || num_outputs <= 0 || input->ndim < 1) return;
    int total_cols = input->shape[input->ndim - 1];
    if (total_cols <= 0 || input->size == 0) return;
    size_t rows = input->size / (size_t)total_cols;
    size_t eb = get_dtype_size(input->dtype);
    const uint8_t* src = (const uint8_t*)input->data;
    int col_off = 0;
    for (int k = 0; k < num_outputs; ++k) {
        int cols_k = split_sizes[k];
        Tensor* out_k = outputs[k];
        if (out_k && out_k->data && cols_k > 0) {
            uint8_t* dst = (uint8_t*)out_k->data;
            size_t row_bytes = (size_t)cols_k * eb;
            size_t src_stride = (size_t)total_cols * eb;
            size_t src_off_bytes = (size_t)col_off * eb;
            #pragma omp parallel for if(rows * (size_t)cols_k >= TENSOR_OMP_THRESHOLD)
            for (size_t r = 0; r < rows; ++r) {
                memcpy(dst + r * row_bytes, src + r * src_stride + src_off_bytes, row_bytes);
            }
        }
        col_off += cols_k;
    }
}

void swiglu_fast_dispatch(const float* pa, const float* pb, float* py, size_t n, float alpha) {
    swiglu_f32_fast(pa, pb, py, n, alpha);
}
