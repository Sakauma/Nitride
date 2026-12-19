#include "tensor_ops_internal.h"

#define DEFINE_VEC_BIN_KERNELS(NAME, OP_SYM) \
TENSOR_TARGET_CLONES \
static void vec_##NAME##_f32_range(const float* __restrict pa, const float* __restrict pb, float* __restrict po, size_t s, size_t e) { \
    for (size_t i = s; i < e; ++i) po[i] = pa[i] OP_SYM pb[i]; \
} \
TENSOR_TARGET_CLONES \
static void vec_##NAME##_f64_range(const double* __restrict pa, const double* __restrict pb, double* __restrict po, size_t s, size_t e) { \
    for (size_t i = s; i < e; ++i) po[i] = pa[i] OP_SYM pb[i]; \
}

DEFINE_VEC_BIN_KERNELS(add, +)
DEFINE_VEC_BIN_KERNELS(sub, -)
DEFINE_VEC_BIN_KERNELS(mul, *)
DEFINE_VEC_BIN_KERNELS(div, /)

#define BINARY_FLOAT_FAST_PATHS(NAME) \
    size_t n = O->size; \
    if (n == 0) return; \
    if (A->dtype == DTYPE_FLOAT32 && B->dtype == DTYPE_FLOAT32 && O->dtype == DTYPE_FLOAT32) { \
        const float* __restrict pa = (const float*)A->data; \
        const float* __restrict pb = (const float*)B->data; \
        float* __restrict po = (float*)O->data; \
        if (n < 65536) { \
            vec_##NAME##_f32_range(pa, pb, po, 0, n); \
        } else { \
            int nt = omp_get_max_threads(); \
            if (nt < 1) nt = 1; \
            size_t chunk = ((n + (size_t)nt - 1) / (size_t)nt + 15) & ~(size_t)15; \
            _Pragma("omp parallel for schedule(static, 1)") \
            for (int t = 0; t < nt; ++t) { \
                size_t s = (size_t)t * chunk; \
                if (s < n) { \
                    size_t e = s + chunk; \
                    if (e > n) e = n; \
                    vec_##NAME##_f32_range(pa, pb, po, s, e); \
                } \
            } \
        } \
        return; \
    } \
    if (A->dtype == DTYPE_FLOAT64 && B->dtype == DTYPE_FLOAT64 && O->dtype == DTYPE_FLOAT64) { \
        const double* __restrict pa = (const double*)A->data; \
        const double* __restrict pb = (const double*)B->data; \
        double* __restrict po = (double*)O->data; \
        if (n < 65536) { \
            vec_##NAME##_f64_range(pa, pb, po, 0, n); \
        } else { \
            int nt = omp_get_max_threads(); \
            if (nt < 1) nt = 1; \
            size_t chunk = ((n + (size_t)nt - 1) / (size_t)nt + 7) & ~(size_t)7; \
            _Pragma("omp parallel for schedule(static, 1)") \
            for (int t = 0; t < nt; ++t) { \
                size_t s = (size_t)t * chunk; \
                if (s < n) { \
                    size_t e = s + chunk; \
                    if (e > n) e = n; \
                    vec_##NAME##_f64_range(pa, pb, po, s, e); \
                } \
            } \
        } \
        return; \
    }

void add_forward(const Tensor* A, const Tensor* B, Tensor* O) {
    if (!A || !B || !O || !A->data || !B->data || !O->data || A->size != B->size || A->size != O->size) {
        return;
    }
    if (IS_INT_TYPE(O->dtype)) {
        BINARY_OP_INT_LOGIC(op_add);
        return;
    }
    BINARY_FLOAT_FAST_PATHS(add)
    #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n; i++) {
        set_tensor_value_from_float(O, i, get_value_as_double(A, i) + get_value_as_double(B, i));
    }
}

void sub_forward(const Tensor* A, const Tensor* B, Tensor* O) {
    if (!A || !B || !O || !A->data || !B->data || !O->data || A->size != B->size || A->size != O->size) {
        return;
    }
    if (IS_INT_TYPE(O->dtype)) {
        BINARY_OP_INT_LOGIC(op_sub);
        return;
    }
    BINARY_FLOAT_FAST_PATHS(sub)
    #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n; i++) {
        set_tensor_value_from_float(O, i, get_value_as_double(A, i) - get_value_as_double(B, i));
    }
}

void mul_forward(const Tensor* A, const Tensor* B, Tensor* O) {
    if (!A || !B || !O || !A->data || !B->data || !O->data || A->size != B->size || A->size != O->size) {
        return;
    }
    if (IS_INT_TYPE(O->dtype)) {
        BINARY_OP_INT_LOGIC(op_mul);
        return;
    }
    BINARY_FLOAT_FAST_PATHS(mul)
    #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n; i++) {
        set_tensor_value_from_float(O, i, get_value_as_double(A, i) * get_value_as_double(B, i));
    }
}

void div_forward(const Tensor* A, const Tensor* B, Tensor* O) {
    if (!A || !B || !O || !A->data || !B->data || !O->data || A->size != B->size || A->size != O->size) {
        return;
    }
    if (IS_INT_TYPE(O->dtype)) {
        BINARY_OP_INT_LOGIC(op_div);
        return;
    }
    BINARY_FLOAT_FAST_PATHS(div)
    #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n; i++) {
        set_tensor_value_from_float(O, i, get_value_as_double(A, i) / get_value_as_double(B, i));
    }
}

void pow_forward(const Tensor* A, const Tensor* B, Tensor* O) {
    if (!A || !B || !O || !A->data || !B->data || !O->data || A->size != O->size || B->size != O->size) return;
    size_t n = O->size;
    if (n == 0) return;

    if (is_integer_dtype(A->dtype) && is_integer_dtype(B->dtype) && is_integer_dtype(O->dtype)) {
        int b_unsigned = is_unsigned_integer_dtype(B->dtype);
        int a_unsigned = is_unsigned_integer_dtype(A->dtype);
        #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
        for (size_t i = 0; i < n; i++) {
            if (!b_unsigned) {
                int64_t s_exp = get_value_as_int64(B, i);
                if (s_exp < 0) {
                    uint64_t neg_res = 0ULL;
                    if (a_unsigned) {
                        uint64_t u_base = get_integer_value_as_uint64(A, i);
                        if (u_base == 1ULL) neg_res = 1ULL;
                    } else {
                        int64_t s_base = get_value_as_int64(A, i);
                        if (s_base == 1) neg_res = 1ULL;
                        else if (s_base == -1) neg_res = (s_exp & 1) ? (uint64_t)(int64_t)(-1) : 1ULL;
                    }
                    set_integer_value_wrapped(O, i, neg_res);
                    continue;
                }
            }
            uint64_t base = get_integer_value_as_uint64(A, i);
            uint64_t exp_val = get_integer_value_as_uint64(B, i);
            uint64_t result = 1ULL;
            while (exp_val > 0) {
                if (exp_val & 1ULL) result *= base;
                exp_val >>= 1;
                if (exp_val) base *= base;
            }
            set_integer_value_wrapped(O, i, result);
        }
        return;
    }

    #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n; i++) {
        double val_a = get_value_as_double(A, i);
        double val_b = get_value_as_double(B, i);
        set_tensor_value_from_float(O, i, pow(val_a, val_b));
    }
}

void max_forward(const Tensor* A, const Tensor* B, Tensor* O) {
    if (!A || !B || !O || !A->data || !B->data || !O->data || A->size != O->size || B->size != O->size) return;
    size_t n = O->size;
    if (n == 0) return;

    if (IS_INT_TYPE(O->dtype)) {
        BINARY_OP_INT_LOGIC(op_max);
        return;
    }
    if (A->dtype == DTYPE_FLOAT32 && B->dtype == DTYPE_FLOAT32 && O->dtype == DTYPE_FLOAT32) {
        const float* __restrict pa = (const float*)A->data;
        const float* __restrict pb = (const float*)B->data;
        float* __restrict po = (float*)O->data;
        #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
        for (size_t i = 0; i < n; i++) {
            float va = pa[i], vb = pb[i];
            po[i] = (isnan(va) || isnan(vb)) ? NAN : (va > vb ? va : vb);
        }
        return;
    }
    #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n; i++) {
        double val_a = get_value_as_double(A, i);
        double val_b = get_value_as_double(B, i);
        double res = (isnan(val_a) || isnan(val_b)) ? NAN : (val_a > val_b ? val_a : val_b);
        set_tensor_value_from_float(O, i, res);
    }
}

void min_forward(const Tensor* A, const Tensor* B, Tensor* O) {
    if (!A || !B || !O || !A->data || !B->data || !O->data || A->size != O->size || B->size != O->size) return;
    size_t n = O->size;
    if (n == 0) return;

    if (IS_INT_TYPE(O->dtype)) {
        BINARY_OP_INT_LOGIC(op_min);
        return;
    }
    if (A->dtype == DTYPE_FLOAT32 && B->dtype == DTYPE_FLOAT32 && O->dtype == DTYPE_FLOAT32) {
        const float* __restrict pa = (const float*)A->data;
        const float* __restrict pb = (const float*)B->data;
        float* __restrict po = (float*)O->data;
        #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
        for (size_t i = 0; i < n; i++) {
            float va = pa[i], vb = pb[i];
            po[i] = (isnan(va) || isnan(vb)) ? NAN : (va < vb ? va : vb);
        }
        return;
    }
    #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n; i++) {
        double val_a = get_value_as_double(A, i);
        double val_b = get_value_as_double(B, i);
        double res = (isnan(val_a) || isnan(val_b)) ? NAN : (val_a < val_b ? val_a : val_b);
        set_tensor_value_from_float(O, i, res);
    }
}
