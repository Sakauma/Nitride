#include "tensor_ops_internal.h"

void flatten_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->size == 0) return;
    if (input->dtype != output->dtype) {
        cast_forward(input, output);
        return;
    }
    size_t elem_size = get_dtype_size(input->dtype);
    memcpy(output->data, input->data, input->size * elem_size);
}

void reshape_forward(const Tensor* input, Tensor* output) {
    flatten_forward(input, output);
}

void transpose_forward(const Tensor* input, Tensor* output, int* perm) {
    if (!input || !output || !input->data || !output->data) return;
    if (input->size != output->size || input->ndim != output->ndim) return;
    int ndim = input->ndim;
    if (ndim < 0 || ndim > MAX_NDIM) return;
    if (output->size == 0) return;
    if (ndim == 0) {
        copy_tensor_element(output, 0, input, 0);
        return;
    }
    if (!perm) return;
    for (int k = 0; k < ndim; k++) {
        if (perm[k] < 0 || perm[k] >= ndim) return;
    }

    if (input->dtype == output->dtype && get_dtype_size(input->dtype) == 4 &&
        ((ndim == 2 && perm[0] == 1 && perm[1] == 0) ||
         (ndim == 3 && perm[0] == 0 && perm[1] == 2 && perm[2] == 1))) {
        int B_cnt = (ndim == 3) ? input->shape[0] : 1;
        int R = input->shape[ndim - 2];
        int C = input->shape[ndim - 1];
        const uint32_t* __restrict src = (const uint32_t*)input->data;
        uint32_t* __restrict dst = (uint32_t*)output->data;
        size_t mat = (size_t)R * (size_t)C;
        #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD && B_cnt > 1)
        for (int b = 0; b < B_cnt; ++b) {
            const uint32_t* __restrict sb = src + (size_t)b * mat;
            uint32_t* __restrict db = dst + (size_t)b * mat;
            for (int r0 = 0; r0 < R; r0 += 32) {
                int r1 = (r0 + 32 < R) ? (r0 + 32) : R;
                for (int c0 = 0; c0 < C; c0 += 32) {
                    int c1 = (c0 + 32 < C) ? (c0 + 32) : C;
                    for (int r = r0; r < r1; ++r) {
                        const uint32_t* __restrict srow = sb + (size_t)r * (size_t)C;
                        for (int c = c0; c < c1; ++c) db[(size_t)c * (size_t)R + (size_t)r] = srow[c];
                    }
                }
            }
        }
        return;
    }

    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int out_coords[MAX_NDIM] = {0};
        int in_coords[MAX_NDIM] = {0};
        get_coords_from_index(i, out_coords, output->shape, ndim);
        for (int k = 0; k < ndim; k++) {
            in_coords[perm[k]] = out_coords[k];
        }
        size_t in_idx = get_index_from_coords(in_coords, input->shape, ndim);
        copy_tensor_element(output, i, input, in_idx);
    }
}

void concat_forward(const Tensor** inputs, int num_inputs, Tensor* output, int axis) {
    if (!inputs || !output || !output->data || num_inputs < 1) return;
    int ndim = output->ndim;
    if (ndim <= 0 || ndim > MAX_NDIM) return;
    if (axis < 0) axis += ndim;
    if (axis < 0 || axis >= ndim) return;
    if (output->size == 0) return;

    int same_dtype = 1;
    for (int k = 0; k < num_inputs; k++) {
        if (!inputs[k] || !inputs[k]->data || inputs[k]->ndim != ndim) return;
        if (inputs[k]->dtype != output->dtype) same_dtype = 0;
    }

    size_t outer_size = 1;
    for (int d = 0; d < axis; d++) outer_size *= (size_t)output->shape[d];
    size_t inner_size = 1;
    for (int d = axis + 1; d < ndim; d++) inner_size *= (size_t)output->shape[d];
    size_t out_axis_dim = (size_t)output->shape[axis];

    if (same_dtype) {
        size_t elem_size = get_dtype_size(output->dtype);
        uint8_t* dst_base = (uint8_t*)output->data;
        #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD && outer_size > 1)
        for (size_t o = 0; o < outer_size; o++) {
            size_t axis_offset = 0;
            for (int k = 0; k < num_inputs; k++) {
                size_t k_axis = (size_t)inputs[k]->shape[axis];
                if (k_axis > 0) {
                    size_t copy_elems = k_axis * inner_size;
                    size_t dst_off = (o * out_axis_dim + axis_offset) * inner_size * elem_size;
                    size_t src_off = o * copy_elems * elem_size;
                    memcpy(dst_base + dst_off, (const uint8_t*)inputs[k]->data + src_off, copy_elems * elem_size);
                    axis_offset += k_axis;
                }
            }
        }
        return;
    }

    int stack_dims[128];
    int* input_dims = (num_inputs <= 128) ? stack_dims : (int*)malloc((size_t)num_inputs * sizeof(int));
    if (!input_dims) return;
    for (int k = 0; k < num_inputs; k++) {
        input_dims[k] = inputs[k]->shape[axis];
    }

    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int coords[MAX_NDIM] = {0};
        get_coords_from_index(i, coords, output->shape, ndim);
        int local_axis_val = coords[axis];
        int input_idx = -1;
        for (int k = 0; k < num_inputs; k++) {
            if (local_axis_val < input_dims[k]) {
                input_idx = k;
                break;
            }
            local_axis_val -= input_dims[k];
        }
        if (input_idx >= 0) {
            coords[axis] = local_axis_val;
            const Tensor* src = inputs[input_idx];
            size_t src_idx = get_index_from_coords(coords, src->shape, ndim);
            copy_tensor_element(output, i, src, src_idx);
        }
    }
    if (input_dims != stack_dims) free(input_dims);
}

void slice_forward(const Tensor* input, Tensor* output, int* starts, int* steps) {
    if (!input || !output || !input->data || !output->data || !starts || !steps) return;
    int ndim = input->ndim;
    if (ndim < 0 || ndim > MAX_NDIM || output->ndim != ndim) return;
    if (output->size == 0) return;

    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int out_coords[MAX_NDIM] = {0};
        int in_coords[MAX_NDIM] = {0};
        get_coords_from_index(i, out_coords, output->shape, ndim);
        int valid = 1;
        for (int d = 0; d < ndim; d++) {
            in_coords[d] = starts[d] + out_coords[d] * steps[d];
            if (in_coords[d] < 0 || in_coords[d] >= input->shape[d]) {
                valid = 0;
                break;
            }
        }
        if (valid) {
            size_t in_idx = get_index_from_coords(in_coords, input->shape, ndim);
            copy_tensor_element(output, i, input, in_idx);
        }
    }
}

void cast_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->size == 0) return;
    if (input->dtype == output->dtype) {
        size_t elem_size = get_dtype_size(input->dtype);
        memcpy(output->data, input->data, input->size * elem_size);
        return;
    }

    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        set_tensor_value_for_cast(output, i, input, i);
    }
}

void bitcast_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    size_t in_elem_size = get_dtype_size(input->dtype);
    size_t out_elem_size = get_dtype_size(output->dtype);
    if (in_elem_size == 0 || in_elem_size != out_elem_size) return;
    if (input->size > 0) {
        memcpy(output->data, input->data, input->size * in_elem_size);
    }
}

void eye_like_forward(Tensor* output, int k) {
    if (!output || !output->data || output->ndim != 2) return;
    int cols = output->shape[1];
    if (cols <= 0 || output->size == 0) return;

    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int row = (int)(i / (size_t)cols);
        int col = (int)(i % (size_t)cols);
        double value = (col == row + k) ? 1.0 : 0.0;
        set_tensor_value_from_float(output, i, value);
    }
}

void expand_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data) return;
    int ndim_in = input->ndim;
    int ndim_out = output->ndim;
    if (ndim_in < 0 || ndim_out < ndim_in || ndim_out > MAX_NDIM) return;
    if (output->size == 0 || input->size == 0) return;

    int offset = ndim_out - ndim_in;
    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int out_coords[MAX_NDIM] = {0};
        int in_coords[MAX_NDIM] = {0};
        if (ndim_out > 0) get_coords_from_index(i, out_coords, output->shape, ndim_out);
        for (int d = 0; d < ndim_in; d++) {
            int out_dim_idx = d + offset;
            in_coords[d] = (input->shape[d] == 1) ? 0 : out_coords[out_dim_idx];
        }
        size_t in_idx = (ndim_in > 0) ? get_index_from_coords(in_coords, input->shape, ndim_in) : 0;
        copy_tensor_element(output, i, input, in_idx);
    }
}

void shape_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !output->data) return;
    if (input->ndim < 0 || output->size < (size_t)input->ndim) return;
    if (output->dtype == DTYPE_INT64) {
        int64_t* out_data = (int64_t*)output->data;
        for (int i = 0; i < input->ndim; i++) {
            out_data[i] = (int64_t)input->shape[i];
        }
    } else {
        for (int i = 0; i < input->ndim; i++) {
            set_tensor_value_from_int(output, (size_t)i, (int64_t)input->shape[i]);
        }
    }
}

void constant_of_shape_forward(Tensor* output, const Tensor* value) {
    if (!output || !output->data || output->size == 0) return;
    size_t loop_size = output->size;
    #pragma omp parallel for if(loop_size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < loop_size; i++) {
        if (value && value->data && value->size > 0) {
            copy_tensor_element(output, i, value, 0);
        } else {
            set_tensor_value_from_float(output, i, 0.0);
        }
    }
}

void range_forward(const Tensor* start, const Tensor* limit, const Tensor* delta, Tensor* output) {
    if (!start || !limit || !delta || !output || !start->data || !delta->data || !output->data) return;
    size_t loop_size = output->size;
    if (loop_size == 0) return;

    if (IS_INT_TYPE(output->dtype) && IS_INT_TYPE(start->dtype) && IS_INT_TYPE(delta->dtype)) {
        uint64_t val_start = get_integer_value_as_uint64(start, 0);
        uint64_t val_delta = get_integer_value_as_uint64(delta, 0);
        #pragma omp parallel for if(loop_size >= TENSOR_OMP_THRESHOLD)
        for (size_t i = 0; i < loop_size; i++) {
            uint64_t res = val_start + (uint64_t)i * val_delta;
            set_integer_value_wrapped(output, i, res);
        }
        return;
    }

    double val_start = get_value_as_double(start, 0);
    double val_delta = get_value_as_double(delta, 0);
    #pragma omp parallel for if(loop_size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < loop_size; i++) {
        double res = val_start + (double)i * val_delta;
        set_tensor_value_from_float(output, i, res);
    }
}

void tile_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data) return;
    int ndim = input->ndim;
    if (ndim < 0 || ndim > MAX_NDIM || output->ndim != ndim) return;
    if (output->size == 0 || input->size == 0) return;
    if (ndim == 0) {
        copy_tensor_element(output, 0, input, 0);
        return;
    }
    for (int d = 0; d < ndim; d++) {
        if (input->shape[d] <= 0) return;
    }

    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int out_coords[MAX_NDIM] = {0};
        int in_coords[MAX_NDIM] = {0};
        get_coords_from_index(i, out_coords, output->shape, ndim);
        for (int d = 0; d < ndim; d++) {
            in_coords[d] = out_coords[d] % input->shape[d];
        }
        size_t in_idx = get_index_from_coords(in_coords, input->shape, ndim);
        copy_tensor_element(output, i, input, in_idx);
    }
}

void size_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !output->data || output->size < 1) return;
    set_tensor_value_from_int(output, 0, (int64_t)input->size);
}
