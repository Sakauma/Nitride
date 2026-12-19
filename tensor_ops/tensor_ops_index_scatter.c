#include "tensor_ops_internal.h"

static inline size_t compute_scatter_nd_target_index(
    const Tensor* data, const Tensor* indices, const Tensor* updates,
    size_t update_idx, int k, int slice_ndim
) {
    int up_coords[MAX_NDIM] = {0};
    int data_coords[MAX_NDIM] = {0};
    int ind_coords[MAX_NDIM] = {0};

    if (updates->ndim > 0) {
        get_coords_from_index(update_idx, up_coords, updates->shape, updates->ndim);
    }
    for (int d = 0; d < indices->ndim - 1; d++) {
        ind_coords[d] = up_coords[d];
    }

    for (int j = 0; j < k; j++) {
        ind_coords[indices->ndim - 1] = j;
        size_t ind_idx = get_index_from_coords(ind_coords, indices->shape, indices->ndim);
        int64_t idx_val = get_value_as_int64(indices, ind_idx);

        if (idx_val < 0) idx_val += data->shape[j];
        if (idx_val < 0) idx_val = 0;
        if (idx_val >= data->shape[j]) idx_val = data->shape[j] - 1;
        data_coords[j] = (int)idx_val;
    }

    for (int j = 0; j < slice_ndim; j++) {
        data_coords[k + j] = up_coords[updates->ndim - slice_ndim + j];
    }
    return get_index_from_coords(data_coords, data->shape, data->ndim);
}

void scatter_nd_forward(Tensor* data, const Tensor* indices, const Tensor* updates, int reduction) {
    if (!data || !indices || !updates || !data->data || !indices->data || !updates->data) return;
    if (indices->ndim < 1 || data->ndim < 1) return;
    if (data->ndim > MAX_NDIM || indices->ndim > MAX_NDIM || updates->ndim > MAX_NDIM) return;

    int k = indices->shape[indices->ndim - 1];
    int r = data->ndim;
    if (k < 0 || k > r) return;
    for (int j = 0; j < k; j++) {
        if (data->shape[j] <= 0) return;
    }

    size_t loop_size = updates->size;
    if (loop_size == 0 || data->size == 0) return;
    int slice_ndim = r - k;

    if (reduction == 0) {
        for (size_t i = 0; i < loop_size; i++) {
            size_t data_idx = compute_scatter_nd_target_index(data, indices, updates, i, k, slice_ndim);
            apply_scatter_update(data, data_idx, updates, i, 0);
        }
        return;
    }

    #pragma omp parallel for if(loop_size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < loop_size; i++) {
        size_t data_idx = compute_scatter_nd_target_index(data, indices, updates, i, k, slice_ndim);
        double val = get_value_as_double(updates, i);

        if (reduction == 1) {
            switch (data->dtype) {
                OMP_ATOMIC_DISPATCH(DTYPE_FLOAT32, float, +=)
                OMP_ATOMIC_DISPATCH(DTYPE_FLOAT64, double, +=)
                default:
                    #pragma omp critical
                    {
                        apply_scatter_update(data, data_idx, updates, i, reduction);
                    }
                    break;
            }
        } else if (reduction == 2) {
            switch (data->dtype) {
                OMP_ATOMIC_DISPATCH(DTYPE_FLOAT32, float, *=)
                OMP_ATOMIC_DISPATCH(DTYPE_FLOAT64, double, *=)
                default:
                    #pragma omp critical
                    {
                        apply_scatter_update(data, data_idx, updates, i, reduction);
                    }
                    break;
            }
        } else if (reduction == 3 || reduction == 4) {
            #pragma omp critical
            {
                apply_scatter_update(data, data_idx, updates, i, reduction);
            }
        }
    }
}

void tensor_scatter_forward(const Tensor* past_cache, const Tensor* update, const Tensor* write_indices, Tensor* output, int axis, int mode) {
    if (!past_cache || !update || !output || !past_cache->data || !update->data || !output->data) return;
    if (past_cache->ndim != update->ndim || past_cache->ndim != output->ndim) return;
    if (past_cache->ndim <= 0 || past_cache->ndim > MAX_NDIM) return;

    int rank = past_cache->ndim;
    if (axis < 0) axis += rank;
    if (axis <= 0 || axis >= rank) return;

    for (int d = 0; d < rank; d++) {
        if (output->shape[d] != past_cache->shape[d]) return;
        if (d == axis) {
            if (update->shape[d] > past_cache->shape[d]) return;
        } else if (update->shape[d] != past_cache->shape[d]) {
            return;
        }
    }

    if (output->dtype == past_cache->dtype) {
        memcpy(output->data, past_cache->data, output->size * get_dtype_size(output->dtype));
    } else {
        #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
        for (size_t i = 0; i < output->size; i++) {
            copy_tensor_element(output, i, past_cache, i);
        }
    }

    int max_sequence_length = past_cache->shape[axis];
    int sequence_length = update->shape[axis];
    if (max_sequence_length <= 0 || sequence_length <= 0 || update->size == 0) return;

    #pragma omp parallel for if(update->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < update->size; i++) {
        int update_coords[MAX_NDIM] = {0};
        int target_coords[MAX_NDIM] = {0};
        get_coords_from_index(i, update_coords, update->shape, rank);
        for (int d = 0; d < rank; d++) {
            target_coords[d] = update_coords[d];
        }

        int batch_index = update_coords[0];
        int64_t write_start = (write_indices && write_indices->data && (size_t)batch_index < write_indices->size)
            ? get_value_as_int64(write_indices, (size_t)batch_index)
            : 0;
        int64_t target_sequence = write_start + update_coords[axis];
        if (mode == 1) {
            target_sequence %= max_sequence_length;
            if (target_sequence < 0) target_sequence += max_sequence_length;
        } else if (target_sequence < 0 || target_sequence >= max_sequence_length) {
            continue;
        }
        target_coords[axis] = (int)target_sequence;

        size_t target_idx = get_index_from_coords(target_coords, output->shape, rank);
        copy_tensor_element(output, target_idx, update, i);
    }
}

void scatter_elements_forward(Tensor* data, const Tensor* indices, const Tensor* updates, int axis, int reduction) {
    if (!data || !indices || !updates || !data->data || !indices->data || !updates->data) return;
    int ndim = data->ndim;
    if (ndim <= 0 || ndim > MAX_NDIM || updates->ndim != ndim || indices->ndim != ndim) return;
    if (axis < 0) axis += ndim;
    if (axis < 0 || axis >= ndim || data->shape[axis] <= 0) return;

    size_t loop_size = updates->size;
    if (loop_size == 0 || indices->size < loop_size || data->size == 0) return;

    if (reduction == 0) {
        for (size_t i = 0; i < loop_size; i++) {
            int coords[MAX_NDIM] = {0};
            get_coords_from_index(i, coords, updates->shape, ndim);
            int64_t idx_val = get_value_as_int64(indices, i);
            if (idx_val < 0) idx_val += data->shape[axis];
            if (idx_val < 0) idx_val = 0;
            if (idx_val >= data->shape[axis]) idx_val = data->shape[axis] - 1;
            coords[axis] = (int)idx_val;
            size_t data_idx = get_index_from_coords(coords, data->shape, ndim);
            apply_scatter_update(data, data_idx, updates, i, 0);
        }
        return;
    }

    #pragma omp parallel for if(loop_size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < loop_size; i++) {
        int coords[MAX_NDIM] = {0};
        get_coords_from_index(i, coords, updates->shape, ndim);

        int64_t idx_val = get_value_as_int64(indices, i);
        if (idx_val < 0) idx_val += data->shape[axis];
        if (idx_val < 0) idx_val = 0;
        if (idx_val >= data->shape[axis]) idx_val = data->shape[axis] - 1;
        coords[axis] = (int)idx_val;

        size_t data_idx = get_index_from_coords(coords, data->shape, ndim);
        double val = get_value_as_double(updates, i);

        if (reduction == 1) {
            switch (data->dtype) {
                OMP_ATOMIC_DISPATCH(DTYPE_FLOAT32, float, +=)
                OMP_ATOMIC_DISPATCH(DTYPE_FLOAT64, double, +=)
                default:
                    #pragma omp critical
                    {
                        apply_scatter_update(data, data_idx, updates, i, reduction);
                    }
                    break;
            }
        } else if (reduction == 2) {
            switch (data->dtype) {
                OMP_ATOMIC_DISPATCH(DTYPE_FLOAT32, float, *=)
                OMP_ATOMIC_DISPATCH(DTYPE_FLOAT64, double, *=)
                default:
                    #pragma omp critical
                    {
                        apply_scatter_update(data, data_idx, updates, i, reduction);
                    }
                    break;
            }
        } else if (reduction == 3 || reduction == 4) {
            #pragma omp critical
            {
                apply_scatter_update(data, data_idx, updates, i, reduction);
            }
        }
    }
}
