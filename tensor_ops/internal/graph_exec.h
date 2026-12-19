#ifndef TENSOR_OPS_INTERNAL_GRAPH_EXEC_H
#define TENSOR_OPS_INTERNAL_GRAPH_EXEC_H

#include "fast_math.h"

TENSOR_TARGET_CLONES
static void bcast_bin_f32_scalar_rhs(const float* __restrict pa, float b0, float* __restrict po, size_t n, int op, float alpha) {
    switch (op) {
        case GOP_ADD:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) po[i] = pa[i] + b0;
            break;
        case GOP_SUB:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) po[i] = pa[i] - b0;
            break;
        case GOP_MUL:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) po[i] = pa[i] * b0;
            break;
        case GOP_DIV: {
            float inv = 1.0f / b0;
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) po[i] = (b0 != 0.0f && isfinite(inv)) ? (pa[i] * inv) : (pa[i] / b0);
            break;
        }
        case GOP_SWIGLU:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) po[i] = fast_swishf_ieee(pa[i], alpha) * b0;
            break;
        default:
            break;
    }
}

TENSOR_TARGET_CLONES
static void bcast_bin_f32_scalar_lhs(float a0, const float* __restrict pb, float* __restrict po, size_t n, int op, float alpha) {
    switch (op) {
        case GOP_ADD:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) po[i] = a0 + pb[i];
            break;
        case GOP_SUB:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) po[i] = a0 - pb[i];
            break;
        case GOP_MUL:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) po[i] = a0 * pb[i];
            break;
        case GOP_DIV:
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) po[i] = a0 / pb[i];
            break;
        case GOP_SWIGLU: {
            float sw = fast_swishf_ieee(a0, alpha);
            #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
            for (size_t i = 0; i < n; ++i) po[i] = sw * pb[i];
            break;
        }
        default:
            break;
    }
}

TENSOR_TARGET_CLONES
static void bcast_bin_f32_row_rhs(const float* __restrict pa, const float* __restrict pb, float* __restrict po, size_t rows, size_t cols, int op, float alpha) {
    #pragma omp parallel for if(rows * cols >= TENSOR_OMP_THRESHOLD)
    for (size_t r = 0; r < rows; ++r) {
        size_t base = r * cols;
        if (op == GOP_ADD) {
            for (size_t c = 0; c < cols; ++c) po[base + c] = pa[base + c] + pb[c];
        } else if (op == GOP_SUB) {
            for (size_t c = 0; c < cols; ++c) po[base + c] = pa[base + c] - pb[c];
        } else if (op == GOP_MUL) {
            for (size_t c = 0; c < cols; ++c) po[base + c] = pa[base + c] * pb[c];
        } else if (op == GOP_DIV) {
            for (size_t c = 0; c < cols; ++c) po[base + c] = pa[base + c] / pb[c];
        } else if (op == GOP_SWIGLU) {
            for (size_t c = 0; c < cols; ++c) po[base + c] = fast_swishf_ieee(pa[base + c], alpha) * pb[c];
        }
    }
}

static inline size_t gexec_bcast_index(size_t out_idx, const Tensor* out_t, const Tensor* in_t, const size_t* in_strides) {
    if (in_t->ndim == 0 || in_t->size <= 1) return 0;
    int off = out_t->ndim - in_t->ndim;
    size_t rem = out_idx, flat = 0;
    for (int d = out_t->ndim - 1; d >= 0; --d) {
        size_t dim_sz = (size_t)(out_t->shape[d] > 0 ? out_t->shape[d] : 1);
        size_t coord = rem % dim_sz;
        rem /= dim_sz;
        int in_d = d - off;
        if (in_d >= 0 && in_t->shape[in_d] > 1) {
            flat += coord * in_strides[in_d];
        }
    }
    return flat;
}

static inline int gexec_is_trailing_1d(const Tensor* full_t, const Tensor* vec_t) {
    if (vec_t->ndim == 1 && full_t->ndim >= 1 && vec_t->shape[0] == full_t->shape[full_t->ndim - 1]) return 1;
    if (vec_t->ndim == full_t->ndim && full_t->ndim >= 1 && vec_t->shape[vec_t->ndim - 1] == full_t->shape[full_t->ndim - 1]) {
        for (int i = 0; i < vec_t->ndim - 1; ++i) {
            if (vec_t->shape[i] != 1) return 0;
        }
        return 1;
    }
    return 0;
}

static void gexec_binary_dispatch(const Tensor* A, const Tensor* B, Tensor* O, int op, float alpha) {
    if (!A || !B || !O || !A->data || !B->data || !O->data || O->size == 0) return;
    int same = (A->size == O->size && B->size == O->size && A->ndim == B->ndim);
    if (same) {
        for (int d = 0; d < A->ndim; ++d) {
            if (A->shape[d] != B->shape[d]) { same = 0; break; }
        }
    }
    if (same) {
        switch (op) {
            case GOP_ADD: add_forward(A, B, O); return;
            case GOP_SUB: sub_forward(A, B, O); return;
            case GOP_MUL: mul_forward(A, B, O); return;
            case GOP_DIV: div_forward(A, B, O); return;
            case GOP_POW: pow_forward(A, B, O); return;
            case GOP_MAX: max_forward(A, B, O); return;
            case GOP_MIN: min_forward(A, B, O); return;
            case GOP_SWIGLU: swiglu_forward(A, B, O, alpha); return;
            default: break;
        }
    }

    int all_f32 = (A->dtype == DTYPE_FLOAT32 && B->dtype == DTYPE_FLOAT32 && O->dtype == DTYPE_FLOAT32);
    if (all_f32 && (op == GOP_ADD || op == GOP_SUB || op == GOP_MUL || op == GOP_DIV || op == GOP_SWIGLU)) {
        const float* pa = (const float*)A->data;
        const float* pb = (const float*)B->data;
        float* po = (float*)O->data;
        if (A->size == O->size && B->size == 1) {
            bcast_bin_f32_scalar_rhs(pa, pb[0], po, O->size, op, alpha);
            return;
        }
        if (B->size == O->size && A->size == 1) {
            bcast_bin_f32_scalar_lhs(pa[0], pb, po, O->size, op, alpha);
            return;
        }
        if (A->size == O->size && B->size > 1 && gexec_is_trailing_1d(O, B)) {
            size_t cols = B->size;
            bcast_bin_f32_row_rhs(pa, pb, po, O->size / cols, cols, op, alpha);
            return;
        }
        if (B->size == O->size && A->size > 1 && op == GOP_ADD && gexec_is_trailing_1d(O, A)) {
            size_t cols = A->size;
            bcast_bin_f32_row_rhs(pb, pa, po, O->size / cols, cols, GOP_ADD, alpha);
            return;
        }
        if (B->size == O->size && A->size > 1 && op == GOP_MUL && gexec_is_trailing_1d(O, A)) {
            size_t cols = A->size;
            bcast_bin_f32_row_rhs(pb, pa, po, O->size / cols, cols, GOP_MUL, alpha);
            return;
        }
    }

    size_t sa[MAX_NDIM] = {0}, sb[MAX_NDIM] = {0};
    if (A->ndim > 0) {
        sa[A->ndim - 1] = 1;
        for (int d = A->ndim - 2; d >= 0; --d) sa[d] = sa[d + 1] * (size_t)(A->shape[d + 1] > 0 ? A->shape[d + 1] : 1);
    }
    if (B->ndim > 0) {
        sb[B->ndim - 1] = 1;
        for (int d = B->ndim - 2; d >= 0; --d) sb[d] = sb[d + 1] * (size_t)(B->shape[d + 1] > 0 ? B->shape[d + 1] : 1);
    }

    if (IS_INT_TYPE(O->dtype) && (op == GOP_ADD || op == GOP_SUB || op == GOP_MUL || op == GOP_DIV || op == GOP_MAX || op == GOP_MIN)) {
        int uns = is_unsigned_integer_dtype(O->dtype);
        #pragma omp parallel for if(O->size >= TENSOR_OMP_THRESHOLD)
        for (size_t i = 0; i < O->size; ++i) {
            size_t ia = gexec_bcast_index(i, O, A, sa);
            size_t ib = gexec_bcast_index(i, O, B, sb);
            if (uns) {
                uint64_t va = get_integer_value_as_uint64(A, ia), vb = get_integer_value_as_uint64(B, ib), r = 0;
                if (op == GOP_ADD) r = op_add_u(va, vb);
                else if (op == GOP_SUB) r = op_sub_u(va, vb);
                else if (op == GOP_MUL) r = op_mul_u(va, vb);
                else if (op == GOP_DIV) r = op_div_u(va, vb);
                else if (op == GOP_MAX) r = op_max_u(va, vb);
                else r = op_min_u(va, vb);
                set_integer_value_wrapped(O, i, r);
            } else {
                int64_t va = get_value_as_int64(A, ia), vb = get_value_as_int64(B, ib), r = 0;
                if (op == GOP_ADD) r = op_add(va, vb);
                else if (op == GOP_SUB) r = op_sub(va, vb);
                else if (op == GOP_MUL) r = op_mul(va, vb);
                else if (op == GOP_DIV) r = op_div(va, vb);
                else if (op == GOP_MAX) r = op_max(va, vb);
                else r = op_min(va, vb);
                set_integer_value_wrapped(O, i, (uint64_t)r);
            }
        }
        return;
    }

    #pragma omp parallel for if(O->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < O->size; ++i) {
        size_t ia = gexec_bcast_index(i, O, A, sa);
        size_t ib = gexec_bcast_index(i, O, B, sb);
        double va = get_value_as_double(A, ia), vb = get_value_as_double(B, ib), r = 0.0;
        switch (op) {
            case GOP_ADD: r = va + vb; break;
            case GOP_SUB: r = va - vb; break;
            case GOP_MUL: r = va * vb; break;
            case GOP_DIV: r = va / vb; break;
            case GOP_POW: r = pow(va, vb); break;
            case GOP_MAX: r = (isnan(va) || isnan(vb)) ? NAN : (va > vb ? va : vb); break;
            case GOP_MIN: r = (isnan(va) || isnan(vb)) ? NAN : (va < vb ? va : vb); break;
            case GOP_SWIGLU: {
                double z = (double)alpha * va;
                double sig = z >= 0.0 ? (1.0 / (1.0 + exp(-z))) : (exp(z) / (1.0 + exp(z)));
                r = (va * sig) * vb;
                break;
            }
            default: break;
        }
        set_tensor_value_from_float(O, i, r);
    }
}

static void gexec_where_dispatch(const Tensor* C, const Tensor* X, const Tensor* Y, Tensor* O) {
    if (!C || !X || !Y || !O || !C->data || !X->data || !Y->data || !O->data || O->size == 0) return;
    if (C->size == O->size && X->size == O->size && Y->size == O->size) {
        where_forward(C, X, Y, O);
        return;
    }
    size_t sc[MAX_NDIM] = {0}, sx[MAX_NDIM] = {0}, sy[MAX_NDIM] = {0};
    if (C->ndim > 0) { sc[C->ndim - 1] = 1; for (int d = C->ndim - 2; d >= 0; --d) sc[d] = sc[d + 1] * (size_t)(C->shape[d + 1] > 0 ? C->shape[d + 1] : 1); }
    if (X->ndim > 0) { sx[X->ndim - 1] = 1; for (int d = X->ndim - 2; d >= 0; --d) sx[d] = sx[d + 1] * (size_t)(X->shape[d + 1] > 0 ? X->shape[d + 1] : 1); }
    if (Y->ndim > 0) { sy[Y->ndim - 1] = 1; for (int d = Y->ndim - 2; d >= 0; --d) sy[d] = sy[d + 1] * (size_t)(Y->shape[d + 1] > 0 ? Y->shape[d + 1] : 1); }
    #pragma omp parallel for if(O->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < O->size; ++i) {
        size_t ic = gexec_bcast_index(i, O, C, sc);
        int cond = is_integer_dtype(C->dtype) ? (get_integer_value_as_uint64(C, ic) != 0ULL) : (get_value_as_double(C, ic) != 0.0);
        if (cond) copy_tensor_element(O, i, X, gexec_bcast_index(i, O, X, sx));
        else copy_tensor_element(O, i, Y, gexec_bcast_index(i, O, Y, sy));
    }
}

#endif
