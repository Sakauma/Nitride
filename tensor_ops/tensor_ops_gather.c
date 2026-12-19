#include "tensor_ops_internal.h"

void gather_forward(const Tensor* data, const Tensor* indices, Tensor* output, int axis) {
    if (!data || !indices || !output) return;

    int ndim_data = data->ndim;
    int ndim_indices = indices->ndim;
    int ndim_out = output->ndim;

    if (axis < 0) axis += ndim_data;
    if (axis < 0 || axis >= ndim_data) return;

    int axis_dim_limit = data->shape[axis];
    if (output->size == 0 || axis_dim_limit <= 0) return;

    if (data->dtype == output->dtype && (indices->dtype == DTYPE_INT64 || indices->dtype == DTYPE_INT32)) {
        size_t outer = 1;
        for (int j = 0; j < axis; j++) outer *= (size_t)data->shape[j];
        size_t inner = 1;
        for (int j = axis + 1; j < ndim_data; j++) inner *= (size_t)data->shape[j];
        size_t num_idx = indices->size;
        size_t elem_size = get_dtype_size(data->dtype);
        size_t slice_bytes = inner * elem_size;
        if (outer * num_idx * inner == output->size && slice_bytes > 0) {
            const uint8_t* __restrict src_base = (const uint8_t*)data->data;
            uint8_t* __restrict dst_base = (uint8_t*)output->data;
            const int64_t* idx64 = (indices->dtype == DTYPE_INT64) ? (const int64_t*)indices->data : NULL;
            const int32_t* idx32 = (indices->dtype == DTYPE_INT32) ? (const int32_t*)indices->data : NULL;
            size_t total_slices = outer * num_idx;
            #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD && total_slices > 1)
            for (size_t s = 0; s < total_slices; s++) {
                size_t o = s / num_idx;
                size_t k = s % num_idx;
                int64_t iv = idx64 ? idx64[k] : (int64_t)idx32[k];
                if (iv < 0) iv += axis_dim_limit;
                if (iv < 0 || iv >= axis_dim_limit) iv = 0;
                const uint8_t* src = src_base + (o * (size_t)axis_dim_limit + (size_t)iv) * slice_bytes;
                uint8_t* dst = dst_base + s * slice_bytes;
                memcpy(dst, src, slice_bytes);
            }
            return;
        }
    }

    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int out_coords[MAX_NDIM];
        int data_coords[MAX_NDIM];
        int indices_coords[MAX_NDIM];

        get_coords_from_index(i, out_coords, output->shape, ndim_out);
        for (int j = 0; j < ndim_indices; j++) {
            indices_coords[j] = out_coords[axis + j];
        }

        size_t idx_idx = get_index_from_coords(indices_coords, indices->shape, ndim_indices);
        int64_t index_val = get_value_as_int64(indices, idx_idx);

        if (index_val < 0) index_val += axis_dim_limit;
        if (index_val < 0 || index_val >= axis_dim_limit) index_val = 0;

        for (int j = 0; j < axis; j++) {
            data_coords[j] = out_coords[j];
        }
        data_coords[axis] = (int)index_val;
        for (int j = axis + 1; j < ndim_data; j++) {
            data_coords[j] = out_coords[j - 1 + ndim_indices];
        }

        size_t data_idx = get_index_from_coords(data_coords, data->shape, ndim_data);
        copy_tensor_element(output, i, data, data_idx);
    }
}

void gather_nd_forward(const Tensor* data, const Tensor* indices, Tensor* output, int batch_dims) {
    if (!data || !indices || !output) return;

    int k = indices->shape[indices->ndim - 1];
    int r = data->ndim;
    int q = indices->ndim - 1;
    int slice_ndim = r - k - batch_dims;

    _Pragma("omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)")
    for (size_t i = 0; i < output->size; i++) {
        int out_coords[MAX_NDIM];
        int ind_coords[MAX_NDIM];
        int data_coords[MAX_NDIM];

        get_coords_from_index(i, out_coords, output->shape, output->ndim);
        for (int b = 0; b < batch_dims; b++) {
            data_coords[b] = out_coords[b];
            ind_coords[b] = out_coords[b];
        }

        for (int j = batch_dims; j < q; j++) {
            ind_coords[j] = out_coords[j];
        }

        for (int j = 0; j < k; j++) {
            ind_coords[q] = j;
            size_t ind_idx = get_index_from_coords(ind_coords, indices->shape, indices->ndim);
            int64_t idx_val = get_value_as_int64(indices, ind_idx);

            int data_dim_idx = batch_dims + j;
            if (idx_val < 0) idx_val += data->shape[data_dim_idx];
            if (idx_val < 0) idx_val = 0;
            if (idx_val >= data->shape[data_dim_idx]) idx_val = data->shape[data_dim_idx] - 1;

            data_coords[data_dim_idx] = (int)idx_val;
        }

        for (int j = 0; j < slice_ndim; j++) {
            data_coords[batch_dims + k + j] = out_coords[q + j];
        }

        size_t data_idx = get_index_from_coords(data_coords, data->shape, data->ndim);
        copy_tensor_element(output, i, data, data_idx);
    }
}

void gather_elements_forward(const Tensor* data, const Tensor* indices, Tensor* output, int axis) {
    if (!data || !indices || !output) return;

    int ndim = data->ndim;
    if (axis < 0) axis += ndim;

    _Pragma("omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)")
    for (size_t i = 0; i < output->size; i++) {
        int coords[MAX_NDIM] = {0};
        get_coords_from_index(i, coords, output->shape, ndim);

        int64_t idx_val = get_value_as_int64(indices, i);
        if (idx_val < 0) idx_val += data->shape[axis];
        if (idx_val < 0) idx_val = 0;
        if (idx_val >= data->shape[axis]) idx_val = data->shape[axis] - 1;

        coords[axis] = (int)idx_val;

        size_t data_idx = get_index_from_coords(coords, data->shape, ndim);
        copy_tensor_element(output, i, data, data_idx);
    }
}
