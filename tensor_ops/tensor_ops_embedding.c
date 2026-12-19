#include "tensor_ops_internal.h"

static inline size_t rotary_embedding_index(int rank, int batch, int head, int sequence, int dim, int num_heads, int sequence_length, int head_size) {
    if (rank == 4) {
        return (((size_t)batch * (size_t)num_heads + (size_t)head) * (size_t)sequence_length + (size_t)sequence) * (size_t)head_size + (size_t)dim;
    }
    return ((size_t)batch * (size_t)sequence_length + (size_t)sequence) * ((size_t)num_heads * (size_t)head_size)
         + (size_t)head * (size_t)head_size + (size_t)dim;
}

static inline size_t rotary_embedding_cache_base(
    const Tensor* cache, const Tensor* position_ids, int batch, int sequence,
    int sequence_length, int cache_last_dim
) {
    if (position_ids && position_ids->data && position_ids->size > 0) {
        size_t pos_idx = 0;
        if (position_ids->size == 1) {
            pos_idx = 0;
        } else if (position_ids->ndim == 1) {
            if (sequence >= position_ids->shape[0]) return (size_t)-1;
            pos_idx = (size_t)sequence;
        } else if (position_ids->ndim == 2) {
            int p_batch = (position_ids->shape[0] == 1) ? 0 : batch;
            int p_seq = (position_ids->shape[1] == 1) ? 0 : sequence;
            if (p_batch < 0 || p_batch >= position_ids->shape[0] || p_seq < 0 || p_seq >= position_ids->shape[1]) {
                return (size_t)-1;
            }
            pos_idx = (size_t)p_batch * (size_t)position_ids->shape[1] + (size_t)p_seq;
        } else {
            size_t flat = (size_t)batch * (size_t)sequence_length + (size_t)sequence;
            if (flat >= position_ids->size) return (size_t)-1;
            pos_idx = flat;
        }
        int64_t pos = get_value_as_int64(position_ids, pos_idx);
        if (pos < 0) return (size_t)-1;
        if (cache->ndim == 2) {
            if (pos >= cache->shape[0]) return (size_t)-1;
            return (size_t)pos * (size_t)cache_last_dim;
        }
        if (cache->ndim == 3) {
            int c_batch = (cache->shape[0] == 1) ? 0 : batch;
            if (c_batch < 0 || c_batch >= cache->shape[0] || pos >= cache->shape[1]) return (size_t)-1;
            return ((size_t)c_batch * (size_t)cache->shape[1] + (size_t)pos) * (size_t)cache_last_dim;
        }
        return (size_t)-1;
    }

    if (cache->ndim == 2) {
        if (sequence >= cache->shape[0]) return (size_t)-1;
        return (size_t)sequence * (size_t)cache_last_dim;
    }
    if (cache->ndim == 3) {
        int c_batch = (cache->shape[0] == 1) ? 0 : batch;
        if (c_batch < 0 || c_batch >= cache->shape[0] || sequence >= cache->shape[1]) return (size_t)-1;
        return ((size_t)c_batch * (size_t)cache->shape[1] + (size_t)sequence) * (size_t)cache_last_dim;
    }
    return (size_t)-1;
}

TENSOR_TARGET_CLONES
static inline void rope_head_f32_split(
    const float* __restrict xp,
    const float* __restrict cp,
    const float* __restrict sp,
    float* __restrict yp,
    int rotary_half,
    int rotary_dim,
    int head_size
) {
    for (int p = 0; p < rotary_half; ++p) {
        float x1 = xp[p];
        float x2 = xp[p + rotary_half];
        float c = cp[p];
        float s = sp[p];
        yp[p] = c * x1 - s * x2;
        yp[p + rotary_half] = s * x1 + c * x2;
    }
    for (int d = rotary_dim; d < head_size; ++d) {
        yp[d] = xp[d];
    }
}

TENSOR_TARGET_CLONES
static inline void rope_head_f32_interleaved(
    const float* __restrict xp,
    const float* __restrict cp,
    const float* __restrict sp,
    float* __restrict yp,
    int rotary_half,
    int rotary_dim,
    int head_size
) {
    for (int p = 0; p < rotary_half; ++p) {
        float x1 = xp[2 * p];
        float x2 = xp[2 * p + 1];
        float c = cp[p];
        float s = sp[p];
        yp[2 * p] = c * x1 - s * x2;
        yp[2 * p + 1] = s * x1 + c * x2;
    }
    for (int d = rotary_dim; d < head_size; ++d) {
        yp[d] = xp[d];
    }
}

void rotary_embedding_forward(const Tensor* input, const Tensor* cos_cache, const Tensor* sin_cache,
                              const Tensor* position_ids, Tensor* output,
                              int num_heads, int rotary_embedding_dim, int interleaved) {
    if (!input || !cos_cache || !sin_cache || !output) return;
    if (!input->data || !cos_cache->data || !sin_cache->data || !output->data) return;
    if (input->size != output->size || input->ndim != output->ndim) return;
    if (input->ndim != 3 && input->ndim != 4) return;
    if (input->size == 0) return;

    int rank = input->ndim;
    int batch_size = input->shape[0];
    int sequence_length = 0;
    int head_size = 0;
    if (rank == 4) {
        num_heads = input->shape[1];
        sequence_length = input->shape[2];
        head_size = input->shape[3];
    } else {
        sequence_length = input->shape[1];
        int hidden_size = input->shape[2];
        if (num_heads <= 0 || hidden_size % num_heads != 0) return;
        head_size = hidden_size / num_heads;
    }

    int rotary_dim = rotary_embedding_dim > 0 ? rotary_embedding_dim : head_size;
    if (batch_size <= 0 || sequence_length <= 0 || num_heads <= 0 || head_size <= 0) return;
    if (rotary_dim <= 0 || rotary_dim > head_size || (rotary_dim % 2) != 0) return;
    int rotary_half = rotary_dim / 2;
    if (cos_cache->ndim < 2 || sin_cache->ndim < 2 || cos_cache->size != sin_cache->size) return;
    if (cos_cache->shape[cos_cache->ndim - 1] < rotary_half || sin_cache->shape[sin_cache->ndim - 1] < rotary_half) return;
    int cache_last_dim = cos_cache->shape[cos_cache->ndim - 1];

    int all_f32 = (
        input->dtype == DTYPE_FLOAT32 && cos_cache->dtype == DTYPE_FLOAT32
        && sin_cache->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32
    );

    if (all_f32) {
        const float* in_p = (const float*)input->data;
        const float* cos_p = (const float*)cos_cache->data;
        const float* sin_p = (const float*)sin_cache->data;
        float* out_p = (float*)output->data;

        #pragma omp parallel for collapse(3) if(input->size >= TENSOR_OMP_THRESHOLD)
        for (int b = 0; b < batch_size; ++b) {
            for (int h = 0; h < num_heads; ++h) {
                for (int s = 0; s < sequence_length; ++s) {
                    size_t c_base = rotary_embedding_cache_base(cos_cache, position_ids, b, s, sequence_length, cache_last_dim);
                    if (c_base == (size_t)-1 || c_base + (size_t)rotary_half > cos_cache->size) continue;
                    size_t h_base = rotary_embedding_index(rank, b, h, s, 0, num_heads, sequence_length, head_size);
                    if (interleaved) {
                        rope_head_f32_interleaved(in_p + h_base, cos_p + c_base, sin_p + c_base, out_p + h_base, rotary_half, rotary_dim, head_size);
                    } else {
                        rope_head_f32_split(in_p + h_base, cos_p + c_base, sin_p + c_base, out_p + h_base, rotary_half, rotary_dim, head_size);
                    }
                }
            }
        }
        return;
    }

    #pragma omp parallel for collapse(3) if(input->size >= TENSOR_OMP_THRESHOLD)
    for (int b = 0; b < batch_size; ++b) {
        for (int h = 0; h < num_heads; ++h) {
            for (int s = 0; s < sequence_length; ++s) {
                size_t c_base = rotary_embedding_cache_base(cos_cache, position_ids, b, s, sequence_length, cache_last_dim);
                size_t h_base = rotary_embedding_index(rank, b, h, s, 0, num_heads, sequence_length, head_size);
                for (int d = rotary_dim; d < head_size; ++d) {
                    copy_tensor_element(output, h_base + (size_t)d, input, h_base + (size_t)d);
                }
                if (c_base == (size_t)-1 || c_base + (size_t)rotary_half > cos_cache->size) continue;
                for (int p = 0; p < rotary_half; ++p) {
                    int real_dim = interleaved ? (2 * p) : p;
                    int imag_dim = interleaved ? (2 * p + 1) : (p + rotary_half);
                    double x1 = get_value_as_double(input, h_base + (size_t)real_dim);
                    double x2 = get_value_as_double(input, h_base + (size_t)imag_dim);
                    double cv = get_value_as_double(cos_cache, c_base + (size_t)p);
                    double sv = get_value_as_double(sin_cache, c_base + (size_t)p);
                    set_tensor_value_from_float(output, h_base + (size_t)real_dim, cv * x1 - sv * x2);
                    set_tensor_value_from_float(output, h_base + (size_t)imag_dim, sv * x1 + cv * x2);
                }
            }
        }
    }
}
