#include "tensor_ops_internal.h"

typedef enum {
    REDUCE_NUMERIC_SUM = 0,
    REDUCE_NUMERIC_PROD = 1,
    REDUCE_NUMERIC_MAX = 2,
    REDUCE_NUMERIC_MIN = 3,
} ReduceNumericMode;

TENSOR_TARGET_CLONES
static void reduce_f32_row_inner1(const float* __restrict in_ptr, float* __restrict out_ptr, size_t o_start, size_t o_end, int reduce_dim, float scale) {
    for (size_t o = o_start; o < o_end; ++o) {
        const float* __restrict row = in_ptr + o * (size_t)reduce_dim;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int r = 0;
        for (; r + 4 <= reduce_dim; r += 4) {
            s0 += row[r + 0];
            s1 += row[r + 1];
            s2 += row[r + 2];
            s3 += row[r + 3];
        }
        float sum = (s0 + s1) + (s2 + s3);
        for (; r < reduce_dim; ++r) sum += row[r];
        out_ptr[o] = sum * scale;
    }
}

TENSOR_TARGET_CLONES
static void reduce_f32_slice_strided(const float* __restrict slice_base, float* __restrict dst_base, int reduce_dim, size_t inner, float scale) {
    size_t k0 = 0;
    for (; k0 + 32 <= inner; k0 += 32) {
        float acc0[32] = {0.0f};
        float acc1[32] = {0.0f};
        int r = 0;
        for (; r + 2 <= reduce_dim; r += 2) {
            const float* __restrict src0 = slice_base + (size_t)(r + 0) * inner + k0;
            const float* __restrict src1 = slice_base + (size_t)(r + 1) * inner + k0;
            for (size_t kk = 0; kk < 32; ++kk) {
                acc0[kk] += src0[kk];
                acc1[kk] += src1[kk];
            }
        }
        for (; r < reduce_dim; ++r) {
            const float* __restrict src0 = slice_base + (size_t)r * inner + k0;
            for (size_t kk = 0; kk < 32; ++kk) acc0[kk] += src0[kk];
        }
        for (size_t kk = 0; kk < 32; ++kk) dst_base[k0 + kk] = (acc0[kk] + acc1[kk]) * scale;
    }
    if (k0 < inner) {
        size_t bw = inner - k0;
        float acc0[32] = {0.0f};
        float acc1[32] = {0.0f};
        int r = 0;
        for (; r + 2 <= reduce_dim; r += 2) {
            const float* __restrict src0 = slice_base + (size_t)(r + 0) * inner + k0;
            const float* __restrict src1 = slice_base + (size_t)(r + 1) * inner + k0;
            for (size_t kk = 0; kk < bw; ++kk) {
                acc0[kk] += src0[kk];
                acc1[kk] += src1[kk];
            }
        }
        for (; r < reduce_dim; ++r) {
            const float* __restrict src0 = slice_base + (size_t)r * inner + k0;
            for (size_t kk = 0; kk < bw; ++kk) acc0[kk] += src0[kk];
        }
        for (size_t kk = 0; kk < bw; ++kk) dst_base[k0 + kk] = (acc0[kk] + acc1[kk]) * scale;
    }
}

static int try_reduce_sum_or_mean_f32_single_axis(const Tensor* input, Tensor* output, const ReduceParams* params, int is_mean) {
    if (!input || !output || !params || !input->data || !output->data) return 0;
    if (input->dtype != DTYPE_FLOAT32 || output->dtype != DTYPE_FLOAT32) return 0;
    if (params->num_axes != 1 || !params->axes || input->ndim <= 0) return 0;
    int ax = params->axes[0];
    if (ax < 0) ax += input->ndim;
    if (ax < 0 || ax >= input->ndim) return 0;

    int reduce_dim = input->shape[ax];
    if (reduce_dim <= 0) return 0;
    size_t outer = 1;
    for (int d = 0; d < ax; d++) outer *= (size_t)input->shape[d];
    size_t inner = 1;
    for (int d = ax + 1; d < input->ndim; d++) inner *= (size_t)input->shape[d];
    if (output->size != outer * inner) return 0;

    const float* __restrict in_ptr = (const float*)input->data;
    float* __restrict out_ptr = (float*)output->data;
    float scale = is_mean ? (1.0f / (float)reduce_dim) : 1.0f;

    if (inner == 1) {
        if (input->size < 65536 || outer < 2) {
            reduce_f32_row_inner1(in_ptr, out_ptr, 0, outer, reduce_dim, scale);
        } else {
            int nt = omp_get_max_threads();
            if (nt < 1) nt = 1;
            size_t chunk = (outer + (size_t)nt - 1) / (size_t)nt;
            #pragma omp parallel for schedule(static, 1)
            for (int t = 0; t < nt; ++t) {
                size_t s = (size_t)t * chunk;
                if (s < outer) {
                    size_t e = s + chunk;
                    if (e > outer) e = outer;
                    reduce_f32_row_inner1(in_ptr, out_ptr, s, e, reduce_dim, scale);
                }
            }
        }
        return 1;
    }

    #pragma omp parallel for schedule(static) if(input->size >= 65536 && outer > 1)
    for (size_t o = 0; o < outer; o++) {
        reduce_f32_slice_strided(
            in_ptr + o * (size_t)reduce_dim * inner,
            out_ptr + o * inner,
            reduce_dim,
            inner,
            scale
        );
    }
    return 1;
}

static void reduce_float_numeric_forward(const Tensor* input, Tensor* output, ReduceParams* params, ReduceNumericMode mode) {
    if (!input || !output || !params || !input->data || !output->data) return;
    if (output->size == 0) return;
    if (mode == REDUCE_NUMERIC_SUM && try_reduce_sum_or_mean_f32_single_axis(input, output, params, 0)) {
        return;
    }
    size_t reduce_total_steps = reduce_total_steps_for(input, params);

    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int coords[MAX_NDIM] = {0};
        prepare_reduce_coords(i, input, output, params, coords);

        double acc = 0.0;
        if (mode == REDUCE_NUMERIC_PROD) acc = 1.0;
        else if (mode == REDUCE_NUMERIC_MAX) acc = -INFINITY;
        else if (mode == REDUCE_NUMERIC_MIN) acc = INFINITY;

        for (size_t r = 0; r < reduce_total_steps; r++) {
            update_reduce_coords(input, params, coords, r);
            size_t in_idx = get_index_from_coords(coords, input->shape, input->ndim);
            double val = get_value_as_double(input, in_idx);
            if (mode == REDUCE_NUMERIC_SUM) acc += val;
            else if (mode == REDUCE_NUMERIC_PROD) acc *= val;
            else if (mode == REDUCE_NUMERIC_MAX) {
                if (isnan(val)) { acc = NAN; break; }
                if (val > acc) acc = val;
            } else {
                if (isnan(val)) { acc = NAN; break; }
                if (val < acc) acc = val;
            }
        }

        set_tensor_value_from_float(output, i, acc);
    }
}

static void reduce_float_mean_forward(const Tensor* input, Tensor* output, ReduceParams* params) {
    if (!input || !output || !params || !input->data || !output->data) return;
    if (output->size == 0) return;
    if (try_reduce_sum_or_mean_f32_single_axis(input, output, params, 1)) return;
    size_t reduce_total_steps = reduce_total_steps_for(input, params);
    if (reduce_total_steps == 0) return;

    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int coords[MAX_NDIM] = {0};
        prepare_reduce_coords(i, input, output, params, coords);

        double acc = 0.0;
        for (size_t r = 0; r < reduce_total_steps; r++) {
            update_reduce_coords(input, params, coords, r);
            size_t in_idx = get_index_from_coords(coords, input->shape, input->ndim);
            acc += get_value_as_double(input, in_idx);
        }

        set_tensor_value_from_float(output, i, acc / (double)reduce_total_steps);
    }
}

static void reduce_integer_numeric_forward(const Tensor* input, Tensor* output, ReduceParams* params, ReduceNumericMode mode) {
    if (!input || !output || !params || !input->data || !output->data) return;
    if (output->size == 0) return;
    size_t reduce_total_steps = reduce_total_steps_for(input, params);
    int unsigned_path = is_unsigned_integer_dtype(input->dtype);

    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int coords[MAX_NDIM] = {0};
        prepare_reduce_coords(i, input, output, params, coords);

        uint64_t raw_acc = mode == REDUCE_NUMERIC_PROD ? 1ULL : 0ULL;
        int64_t signed_best = 0;
        int initialized = 0;

        for (size_t r = 0; r < reduce_total_steps; r++) {
            update_reduce_coords(input, params, coords, r);
            size_t in_idx = get_index_from_coords(coords, input->shape, input->ndim);
            uint64_t raw_val = get_integer_value_as_uint64(input, in_idx);

            if (mode == REDUCE_NUMERIC_SUM) {
                raw_acc += raw_val;
            } else if (mode == REDUCE_NUMERIC_PROD) {
                raw_acc *= raw_val;
            } else if (mode == REDUCE_NUMERIC_MAX || mode == REDUCE_NUMERIC_MIN) {
                if (!initialized) {
                    raw_acc = raw_val;
                    signed_best = get_value_as_int64(input, in_idx);
                    initialized = 1;
                } else if (unsigned_path) {
                    int update = mode == REDUCE_NUMERIC_MAX ? raw_val > raw_acc : raw_val < raw_acc;
                    if (update) raw_acc = raw_val;
                } else {
                    int64_t signed_val = get_value_as_int64(input, in_idx);
                    int update = mode == REDUCE_NUMERIC_MAX ? signed_val > signed_best : signed_val < signed_best;
                    if (update) {
                        raw_acc = raw_val;
                        signed_best = signed_val;
                    }
                }
            }
        }

        set_integer_value_wrapped(output, i, raw_acc);
    }
}

static void reduce_integer_mean_forward(const Tensor* input, Tensor* output, ReduceParams* params) {
    if (!input || !output || !params || !input->data || !output->data) return;
    if (output->size == 0) return;
    size_t reduce_total_steps = reduce_total_steps_for(input, params);
    if (reduce_total_steps == 0) return;
    int bits = integer_dtype_bits(input->dtype);
    uint64_t mask = bits > 0 && bits < 64 ? ((1ULL << bits) - 1ULL) : UINT64_MAX;
    int unsigned_path = is_unsigned_integer_dtype(input->dtype);

    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int coords[MAX_NDIM] = {0};
        prepare_reduce_coords(i, input, output, params, coords);

        uint64_t raw_sum = 0ULL;
        for (size_t r = 0; r < reduce_total_steps; r++) {
            update_reduce_coords(input, params, coords, r);
            size_t in_idx = get_index_from_coords(coords, input->shape, input->ndim);
            raw_sum += get_integer_value_as_uint64(input, in_idx);
            raw_sum &= mask;
        }

        double mean_value;
        if (unsigned_path) {
            mean_value = (double)raw_sum / (double)reduce_total_steps;
            if (!isfinite(mean_value) || mean_value < 0.0 || mean_value >= 18446744073709551616.0) {
                set_integer_value_wrapped(output, i, 0ULL);
            } else {
                set_integer_value_wrapped(output, i, (uint64_t)mean_value);
            }
        } else {
            int64_t signed_sum = sign_extend_integer_bits(raw_sum, bits);
            mean_value = (double)signed_sum / (double)reduce_total_steps;
            if (!isfinite(mean_value) || mean_value >= 9223372036854775808.0 || mean_value <= -9223372036854775808.0) {
                set_integer_value_wrapped(output, i, 0x8000000000000000ULL);
            } else if (mean_value < 0.0) {
                set_integer_value_wrapped(output, i, (uint64_t)(int64_t)ceil(mean_value));
            } else {
                set_integer_value_wrapped(output, i, (uint64_t)(int64_t)floor(mean_value));
            }
        }
    }
}

static void reduce_numeric_forward(const Tensor* input, Tensor* output, ReduceParams* params, ReduceNumericMode mode) {
    if (input && output && is_integer_dtype(input->dtype) && is_integer_dtype(output->dtype)) {
        reduce_integer_numeric_forward(input, output, params, mode);
        return;
    }
    reduce_float_numeric_forward(input, output, params, mode);
}

void reduce_sum_forward(const Tensor* input, Tensor* output, ReduceParams* params) {
    reduce_numeric_forward(input, output, params, REDUCE_NUMERIC_SUM);
}

void reduce_mean_forward(const Tensor* input, Tensor* output, ReduceParams* params) {
    if (input && output && is_integer_dtype(input->dtype) && is_integer_dtype(output->dtype)) {
        reduce_integer_mean_forward(input, output, params);
        return;
    }
    reduce_float_mean_forward(input, output, params);
}

void reduce_prod_forward(const Tensor* input, Tensor* output, ReduceParams* params) {
    reduce_numeric_forward(input, output, params, REDUCE_NUMERIC_PROD);
}

void reduce_max_forward(const Tensor* input, Tensor* output, ReduceParams* params) {
    reduce_numeric_forward(input, output, params, REDUCE_NUMERIC_MAX);
}

void reduce_min_forward(const Tensor* input, Tensor* output, ReduceParams* params) {
    reduce_numeric_forward(input, output, params, REDUCE_NUMERIC_MIN);
}
