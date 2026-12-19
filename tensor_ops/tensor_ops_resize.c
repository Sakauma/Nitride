#include "tensor_ops_internal.h"

static inline double resize_transform_coord(
    int out_coord, double scale, int in_dim, int out_dim, int coord_mode
) {
    if (scale == 0.0) return 0.0;
    double x_out = (double)out_coord;
    switch (coord_mode) {
        case 0:
            return (x_out + 0.5) / scale - 0.5;
        case 2:
            return (out_dim > 1) ? ((x_out + 0.5) / scale - 0.5) : 0.0;
        case 3:
            return (x_out + 0.5) / scale;
        case 4:
            return (out_dim > 1) ? (x_out * (double)(in_dim - 1) / (double)(out_dim - 1)) : 0.0;
        case 5: {
            double adjustment = (double)out_dim / (scale * (double)in_dim);
            double center = (double)in_dim * 0.5;
            double offset = center * (1.0 - adjustment);
            return offset + (x_out + 0.5) / scale - 0.5;
        }
        case 1:
        default:
            return x_out / scale;
    }
}

void resize_forward(const Tensor* input, Tensor* output, float* scales, int coord_mode, int mode, int nearest_mode) {
    if (!input || !output || !scales || !input->data || !output->data) return;
    int ndim = input->ndim;
    if (ndim <= 0 || ndim > MAX_NDIM || output->ndim != ndim) return;
    if (output->size == 0 || input->size == 0) return;
    for (int d = 0; d < ndim; d++) {
        if (input->shape[d] <= 0 || output->shape[d] <= 0) return;
    }

    #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < output->size; i++) {
        int out_coords[MAX_NDIM] = {0};
        get_coords_from_index(i, out_coords, output->shape, ndim);

        if (mode == 0) {
            int in_coords[MAX_NDIM] = {0};
            for (int d = 0; d < ndim; d++) {
                double x_in = resize_transform_coord(
                    out_coords[d], (double)scales[d], input->shape[d], output->shape[d], coord_mode
                );

                double rounded;
                if (nearest_mode == 1) {

                    rounded = floor(x_in + 0.5);
                } else if (nearest_mode == 2) {

                    rounded = floor(x_in);
                } else if (nearest_mode == 3) {

                    rounded = ceil(x_in);
                } else {

                    rounded = ceil(x_in - 0.5);
                }

                int in_idx = double_to_int_sat(rounded);
                if (in_idx < 0) in_idx = 0;
                if (in_idx >= input->shape[d]) in_idx = input->shape[d] - 1;
                in_coords[d] = in_idx;
            }
            size_t flat_in = get_index_from_coords(in_coords, input->shape, ndim);
            copy_tensor_element(output, i, input, flat_in);
        } else {
            double real_coords[MAX_NDIM];
            for (int d = 0; d < ndim; d++) {
                double x_in = resize_transform_coord(
                    out_coords[d], (double)scales[d], input->shape[d], output->shape[d], coord_mode
                );
                if (!isfinite(x_in) || x_in < 0.0) x_in = 0.0;
                if (x_in > (double)(input->shape[d] - 1)) x_in = (double)(input->shape[d] - 1);
                real_coords[d] = x_in;
            }

            int num_neighbors = 1 << ndim;
            double weighted_sum = 0.0;
            for (int n = 0; n < num_neighbors; n++) {
                double weight = 1.0;
                int neighbor_coords[MAX_NDIM] = {0};
                for (int d = 0; d < ndim; d++) {
                    double x = real_coords[d];
                    int lower = double_to_int_sat(floor(x));
                    if (lower < 0) lower = 0;
                    if (lower >= input->shape[d]) lower = input->shape[d] - 1;
                    int upper = (lower + 1 < input->shape[d]) ? (lower + 1) : (input->shape[d] - 1);
                    double frac = x - (double)lower;
                    if ((n >> d) & 1) {
                        neighbor_coords[d] = upper;
                        weight *= frac;
                    } else {
                        neighbor_coords[d] = lower;
                        weight *= (1.0 - frac);
                    }
                }
                size_t n_idx = get_index_from_coords(neighbor_coords, input->shape, ndim);
                weighted_sum += get_value_as_double(input, n_idx) * weight;
            }
            set_tensor_value_from_float(output, i, weighted_sum);
        }
    }
}
