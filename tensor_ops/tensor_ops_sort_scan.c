#include "internal/sort.h"

int compare_desc(const void* a, const void* b) {
    TopKElement* e1 = (TopKElement*)a;
    TopKElement* e2 = (TopKElement*)b;

    int nan1 = isnan(e1->value);
    int nan2 = isnan(e2->value);

    if (nan1 && nan2) return (e1->index < e2->index) ? -1 : 1;
    if (nan1) return -1;
    if (nan2) return 1;

    if (e1->value > e2->value) return -1;
    if (e1->value < e2->value) return 1;
    return (e1->index < e2->index) ? -1 : 1;
}

int compare_asc(const void* a, const void* b) {
    TopKElement* e1 = (TopKElement*)a;
    TopKElement* e2 = (TopKElement*)b;

    int nan1 = isnan(e1->value);
    int nan2 = isnan(e2->value);

    if (nan1 && nan2) return (e1->index < e2->index) ? -1 : 1;
    if (nan1) return 1;
    if (nan2) return -1;

    if (e1->value < e2->value) return -1;
    if (e1->value > e2->value) return 1;
    return (e1->index < e2->index) ? -1 : 1;
}

int compare_signed_desc(const void* a, const void* b) {
    TopKElement* e1 = (TopKElement*)a;
    TopKElement* e2 = (TopKElement*)b;
    if (e1->signed_value > e2->signed_value) return -1;
    if (e1->signed_value < e2->signed_value) return 1;
    return (e1->index < e2->index) ? -1 : 1;
}

int compare_signed_asc(const void* a, const void* b) {
    TopKElement* e1 = (TopKElement*)a;
    TopKElement* e2 = (TopKElement*)b;
    if (e1->signed_value < e2->signed_value) return -1;
    if (e1->signed_value > e2->signed_value) return 1;
    return (e1->index < e2->index) ? -1 : 1;
}

int compare_unsigned_desc(const void* a, const void* b) {
    TopKElement* e1 = (TopKElement*)a;
    TopKElement* e2 = (TopKElement*)b;
    if (e1->raw_value > e2->raw_value) return -1;
    if (e1->raw_value < e2->raw_value) return 1;
    return (e1->index < e2->index) ? -1 : 1;
}

int compare_unsigned_asc(const void* a, const void* b) {
    TopKElement* e1 = (TopKElement*)a;
    TopKElement* e2 = (TopKElement*)b;
    if (e1->raw_value < e2->raw_value) return -1;
    if (e1->raw_value > e2->raw_value) return 1;
    return (e1->index < e2->index) ? -1 : 1;
}

void topk_forward(const Tensor* input, Tensor* values, Tensor* indices, int axis, int largest, int sorted, int K) {
    if (!input || !values || !indices) return;
    (void)sorted;

    int ndim = input->ndim;
    if (axis < 0) axis += ndim;

    int axis_dim = input->shape[axis];
    int outer_loops = 1;
    for (int i = 0; i < axis; i++) outer_loops *= input->shape[i];
    int inner_loops = 1;
    for (int i = axis + 1; i < ndim; i++) inner_loops *= input->shape[i];
    int integer_path = is_integer_dtype(input->dtype) && is_integer_dtype(values->dtype);
    int unsigned_path = is_unsigned_integer_dtype(input->dtype);

    #pragma omp parallel for
    for (size_t i = 0; i < (size_t)outer_loops * inner_loops; i++) {

        int inner_idx = i % inner_loops;
        int outer_idx = i / inner_loops;

        TopKElement* buffer = (TopKElement*)malloc(axis_dim * sizeof(TopKElement));
        if (!buffer) continue;

        for (int k = 0; k < axis_dim; k++) {

            size_t idx = (size_t)outer_idx * axis_dim * inner_loops + (size_t)k * inner_loops + inner_idx;
            if (integer_path) {
                buffer[k].raw_value = get_integer_value_as_uint64(input, idx);
                buffer[k].signed_value = get_value_as_int64(input, idx);
            } else {
                buffer[k].value = get_value_as_double(input, idx);
            }
            buffer[k].index = k;
        }

        if (integer_path && unsigned_path) {
            qsort(buffer, axis_dim, sizeof(TopKElement), largest ? compare_unsigned_desc : compare_unsigned_asc);
        } else if (integer_path) {
            qsort(buffer, axis_dim, sizeof(TopKElement), largest ? compare_signed_desc : compare_signed_asc);
        } else if (largest) {
            qsort(buffer, axis_dim, sizeof(TopKElement), compare_desc);
        } else {
            qsort(buffer, axis_dim, sizeof(TopKElement), compare_asc);
        }

        int write_k = (K < axis_dim) ? K : axis_dim;
        for (int k = 0; k < write_k; k++) {

            size_t out_idx = (size_t)outer_idx * K * inner_loops + (size_t)k * inner_loops + inner_idx;

            if (integer_path) {
                set_integer_value_wrapped(values, out_idx, buffer[k].raw_value);
            } else {
                set_tensor_value_from_float(values, out_idx, buffer[k].value);
            }
            set_tensor_value_from_int(indices, out_idx, buffer[k].index);
        }
        free(buffer);
    }
}

void cumsum_forward(const Tensor* input, Tensor* output, int axis, int exclusive, int reverse) {
    if (!input || !output) return;

    int ndim = input->ndim;
    if (axis < 0) axis += ndim;

    int axis_dim = input->shape[axis];
    int outer_loops = 1;
    for (int i = 0; i < axis; i++) outer_loops *= input->shape[i];
    int inner_loops = 1;
    for (int i = axis + 1; i < ndim; i++) inner_loops *= input->shape[i];
    int integer_path = is_integer_dtype(input->dtype) && is_integer_dtype(output->dtype);

    #pragma omp parallel for
    for (size_t i = 0; i < (size_t)outer_loops * inner_loops; i++) {
        int inner_idx = i % inner_loops;
        int outer_idx = i / inner_loops;

        double accumulator = 0.0;
        uint64_t integer_accumulator = 0;

        int start = reverse ? axis_dim - 1 : 0;
        int end   = reverse ? -1 : axis_dim;
        int step  = reverse ? -1 : 1;

        for (int k = start; k != end; k += step) {
            size_t idx = (size_t)outer_idx * axis_dim * inner_loops + (size_t)k * inner_loops + inner_idx;
            if (integer_path) {
                uint64_t val = get_integer_value_as_uint64(input, idx);
                if (exclusive) {
                    set_integer_value_wrapped(output, idx, integer_accumulator);
                    integer_accumulator += val;
                } else {
                    integer_accumulator += val;
                    set_integer_value_wrapped(output, idx, integer_accumulator);
                }
            } else {
                double val = get_value_as_double(input, idx);
                if (exclusive) {
                    set_tensor_value_from_float(output, idx, accumulator);
                    accumulator += val;
                } else {
                    accumulator += val;
                    set_tensor_value_from_float(output, idx, accumulator);
                }
            }
        }
    }
}

void cumprod_forward(const Tensor* input, Tensor* output, int axis, int exclusive, int reverse) {
    if (!input || !output) return;

    int ndim = input->ndim;
    if (axis < 0) axis += ndim;
    if (axis < 0 || axis >= ndim) return;

    int axis_dim = input->shape[axis];
    int outer_loops = 1;
    for (int i = 0; i < axis; i++) outer_loops *= input->shape[i];
    int inner_loops = 1;
    for (int i = axis + 1; i < ndim; i++) inner_loops *= input->shape[i];
    int integer_path = is_integer_dtype(input->dtype) && is_integer_dtype(output->dtype);

    #pragma omp parallel for
    for (size_t i = 0; i < (size_t)outer_loops * inner_loops; i++) {
        int inner_idx = i % inner_loops;
        int outer_idx = i / inner_loops;

        double accumulator = 1.0;
        uint64_t integer_accumulator = 1;

        int start = reverse ? axis_dim - 1 : 0;
        int end = reverse ? -1 : axis_dim;
        int step = reverse ? -1 : 1;

        for (int k = start; k != end; k += step) {
            size_t idx = (size_t)outer_idx * axis_dim * inner_loops + (size_t)k * inner_loops + inner_idx;
            if (integer_path) {
                uint64_t val = get_integer_value_as_uint64(input, idx);
                if (exclusive) {
                    set_integer_value_wrapped(output, idx, integer_accumulator);
                    integer_accumulator *= val;
                } else {
                    integer_accumulator *= val;
                    set_integer_value_wrapped(output, idx, integer_accumulator);
                }
            } else {
                double val = get_value_as_double(input, idx);
                if (exclusive) {
                    set_tensor_value_from_float(output, idx, accumulator);
                    accumulator *= val;
                } else {
                    accumulator *= val;
                    set_tensor_value_from_float(output, idx, accumulator);
                }
            }
        }
    }
}
