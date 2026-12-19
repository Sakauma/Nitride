#include "internal/spatial.h"

void one_hot_forward(const Tensor* indices, const Tensor* values, Tensor* output, int axis) {
    if (!indices || !values || !output || !indices->data || !values->data || !output->data) return;
    if (values->size < 2 || output->ndim <= 0 || output->ndim > MAX_NDIM) return;
    int out_ndim = output->ndim;
    if (axis < 0) axis += out_ndim;
    if (axis < 0 || axis >= out_ndim || output->size == 0) return;

    int depth = output->shape[axis];

    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int out_coords[MAX_NDIM] = {0};
        int idx_coords[MAX_NDIM] = {0};
        get_coords_from_index(i, out_coords, output->shape, out_ndim);

        int k = 0;
        for (int d = 0; d < out_ndim; d++) {
            if (d != axis) idx_coords[k++] = out_coords[d];
        }
        size_t idx_idx = (indices->ndim > 0) ? get_index_from_coords(idx_coords, indices->shape, indices->ndim) : 0;
        int64_t target_idx = get_value_as_int64(indices, idx_idx);
        if (target_idx < 0) target_idx += depth;

        int current_depth_idx = out_coords[axis];
        copy_tensor_element(output, i, values, (current_depth_idx == target_idx) ? 1 : 0);
    }
}

void triangular_forward(const Tensor* input, Tensor* output, int k, int upper) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    int ndim = input->ndim;
    if (ndim < 2 || ndim > MAX_NDIM || input->size == 0) return;

    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        int coords[MAX_NDIM] = {0};
        get_coords_from_index(i, coords, input->shape, ndim);
        int row = coords[ndim - 2];
        int col = coords[ndim - 1];
        int keep = upper ? (col - row >= k) : (col - row <= k);
        if (keep) {
            copy_tensor_element(output, i, input, i);
        } else {
            set_tensor_value_from_float(output, i, 0.0);
        }
    }
}

void depth_to_space_forward(const Tensor* input, Tensor* output, int blocksize, int mode) {
    if (!input || !output || !input->data || !output->data) return;
    if (input->ndim != 4 || output->ndim != 4 || blocksize <= 0) return;
    if (output->size == 0 || input->size != output->size) return;

    int N = input->shape[0];
    int C_out = output->shape[1];
    int H_out = output->shape[2];
    int W_out = output->shape[3];

    #pragma omp parallel for collapse(2) if(output->size >= TENSOR_OMP_THRESHOLD)
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C_out; c++) {
            for (int h = 0; h < H_out; h++) {
                for (int w = 0; w < W_out; w++) {
                    int in_h = h / blocksize;
                    int dy = h % blocksize;
                    int in_w = w / blocksize;
                    int dx = w % blocksize;
                    int in_c = (mode == 0)
                        ? ((dy * blocksize + dx) * C_out + c)
                        : (c * (blocksize * blocksize) + (dy * blocksize + dx));
                    int in_coords[4] = {n, in_c, in_h, in_w};
                    size_t in_idx = get_index_from_coords(in_coords, input->shape, 4);
                    size_t out_idx = (((size_t)n * (size_t)C_out + (size_t)c) * (size_t)H_out + (size_t)h) * (size_t)W_out + (size_t)w;
                    copy_tensor_element(output, out_idx, input, in_idx);
                }
            }
        }
    }
}

void space_to_depth_forward(const Tensor* input, Tensor* output, int blocksize) {
    space_to_depth_mode_forward(input, output, blocksize, 0);
}

void reverse_sequence_forward(const Tensor* input, const Tensor* sequence_lens, Tensor* output, int time_axis, int batch_axis) {
    if (!input || !output || !sequence_lens || !input->data || !output->data || !sequence_lens->data) return;
    int ndim = input->ndim;
    if (ndim < 2 || ndim > MAX_NDIM || output->ndim != ndim || input->size != output->size) return;
    if (time_axis < 0) time_axis += ndim;
    if (batch_axis < 0) batch_axis += ndim;
    if (time_axis < 0 || time_axis >= ndim || batch_axis < 0 || batch_axis >= ndim || time_axis == batch_axis) return;
    if (output->size == 0) return;

    int time_dim = input->shape[time_axis];

    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int coords[MAX_NDIM] = {0};
        get_coords_from_index(i, coords, output->shape, ndim);
        int b_idx = coords[batch_axis];
        int t_idx = coords[time_axis];
        int64_t seq_len = ((size_t)b_idx < sequence_lens->size) ? get_value_as_int64(sequence_lens, (size_t)b_idx) : 0;
        if (seq_len > time_dim) seq_len = time_dim;

        if (seq_len > 0 && t_idx < seq_len) {
            coords[time_axis] = (int)seq_len - 1 - t_idx;
            size_t src_idx = get_index_from_coords(coords, input->shape, ndim);
            copy_tensor_element(output, i, input, src_idx);
        } else {
            copy_tensor_element(output, i, input, i);
        }
    }
}

void compress_forward(const Tensor* input, const Tensor* condition, Tensor* output, int axis) {
    if (!input || !condition || !output || !input->data || !condition->data || !output->data) return;
    int ndim = input->ndim;
    if (ndim < 0 || ndim > MAX_NDIM || output->size == 0) return;
    int flatten_mode = axis < -ndim;
    if (!flatten_mode && axis < 0) axis += ndim;
    if (!flatten_mode && (axis < 0 || axis >= ndim)) return;

    size_t max_cond = flatten_mode ? input->size : (size_t)input->shape[axis];
    size_t cond_len = condition->size < max_cond ? condition->size : max_cond;
    if (cond_len == 0) return;

    size_t* idx_map = (size_t*)malloc(cond_len * sizeof(size_t));
    if (!idx_map) return;
    size_t count = 0;
    for (size_t i = 0; i < cond_len; i++) {
        if (get_value_as_double(condition, i) != 0.0) {
            idx_map[count++] = i;
        }
    }

    if (flatten_mode) {
        size_t limit = output->size < count ? output->size : count;
        #pragma omp parallel for if(limit >= TENSOR_OMP_THRESHOLD)
        for (size_t i = 0; i < limit; i++) {
            copy_tensor_element(output, i, input, idx_map[i]);
        }
        free(idx_map);
        return;
    }

    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int coords[MAX_NDIM] = {0};
        get_coords_from_index(i, coords, output->shape, ndim);
        size_t out_axis_idx = (size_t)coords[axis];
        if (out_axis_idx < count) {
            coords[axis] = (int)idx_map[out_axis_idx];
            size_t src_idx = get_index_from_coords(coords, input->shape, ndim);
            copy_tensor_element(output, i, input, src_idx);
        }
    }
    free(idx_map);
}
