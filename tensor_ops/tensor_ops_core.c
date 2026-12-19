#include "tensor_ops_internal.h"

Tensor* create_tensor(int* shape, int ndim, DataType dtype) {
    if (ndim < 0 || !is_valid_dtype(dtype)) {
        return NULL;
    }

    Tensor* tensor = (Tensor*)malloc(sizeof(Tensor));
    if (!tensor) {
        return NULL;
    }

    tensor->ndim = ndim;
    tensor->shape = NULL;
    if (ndim > 0) {
        if (!shape) {
            free(tensor);
            return NULL;
        }
        size_t shape_bytes = 0;
        if (__builtin_mul_overflow((size_t)ndim, sizeof(int), &shape_bytes)) {
            free(tensor);
            return NULL;
        }
        tensor->shape = (int*)malloc(shape_bytes);
        if (!tensor->shape) {
            free(tensor);
            return NULL;
        }
        memcpy(tensor->shape, shape, shape_bytes);
    }

    tensor->dtype = dtype;
    tensor->size = 1;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] < 0) {
            free(tensor->shape);
            free(tensor);
            return NULL;
        }
        if (__builtin_mul_overflow(tensor->size, (size_t)shape[i], &tensor->size)) {
            free(tensor->shape);
            free(tensor);
            return NULL;
        }
    }

    size_t elem_size = get_dtype_size(dtype);
    if (elem_size == 0) {
        free(tensor->shape);
        free(tensor);
        return NULL;
    }

    size_t alloc_count = tensor->size == 0 ? 1 : tensor->size;
    size_t total_bytes = 0;
    if (__builtin_mul_overflow(alloc_count, elem_size, &total_bytes)) {
        free(tensor->shape);
        free(tensor);
        return NULL;
    }

    tensor->data = calloc(alloc_count, elem_size);
    if (!tensor->data) {
        free(tensor->shape);
        free(tensor);
        return NULL;
    }
    return tensor;
}

void free_tensor(Tensor* tensor) {
    if (tensor) {
        free(tensor->data);
        free(tensor->shape);
        free(tensor);
    }
}
