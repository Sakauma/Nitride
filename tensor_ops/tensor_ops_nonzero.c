#include "tensor_ops_internal.h"

void nonzero_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !output->data || (input->size > 0 && !input->data)) return;

    int ndim = input->ndim;
    int64_t* out_ptr = (int64_t*)output->data;
    size_t current_col = 0;
    int coords[MAX_NDIM];

    for (size_t i = 0; i < input->size; i++) {
        int is_nz = 0;
        if (input->dtype == DTYPE_COMPLEX64) {
            const float* c = (const float*)input->data + 2 * i;
            is_nz = (c[0] != 0.0f || c[1] != 0.0f);
        } else if (input->dtype == DTYPE_COMPLEX128) {
            const double* c = (const double*)input->data + 2 * i;
            is_nz = (c[0] != 0.0 || c[1] != 0.0);
        } else if (is_integer_dtype(input->dtype)) {
            is_nz = (get_integer_value_as_uint64(input, i) != 0ULL);
        } else {
            is_nz = (get_value_as_double(input, i) != 0.0);
        }
        if (is_nz) {
            if (current_col >= (size_t)output->shape[1]) break;
            get_coords_from_index(i, coords, input->shape, ndim);
            for (int d = 0; d < ndim; d++) {
                out_ptr[(size_t)d * (size_t)output->shape[1] + current_col] = (int64_t)coords[d];
            }
            current_col++;
        }
    }
}
