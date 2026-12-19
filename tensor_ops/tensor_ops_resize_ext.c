#include "internal/resize_ext.h"

static void resize_nearest_ext(
    const Tensor* input, Tensor* output, const double* scales, const double* roi,
    const int* active_mask, int coord_mode, int nearest_mode, float extrapolation_value
) {
    int ndim = input->ndim;
    int* map_idx[MAX_NDIM] = {0};
    uint8_t* extrap_mask[MAX_NDIM] = {0};
    size_t in_strides[MAX_NDIM] = {0};
    in_strides[ndim - 1] = 1;
    for (int d = ndim - 2; d >= 0; --d) {
        in_strides[d] = in_strides[d + 1] * (size_t)input->shape[d + 1];
    }

    int alloc_ok = 1;
    for (int d = 0; d < ndim; ++d) {
        int out_d = output->shape[d], in_d = input->shape[d];
        map_idx[d] = (int*)malloc((size_t)out_d * sizeof(int));
        extrap_mask[d] = (uint8_t*)calloc((size_t)out_d, sizeof(uint8_t));
        if (!map_idx[d] || !extrap_mask[d]) {
            alloc_ok = 0;
            break;
        }
        double r0 = roi ? roi[d] : 0.0;
        double r1 = roi ? roi[ndim + d] : 1.0;
        if (!active_mask[d]) {
            for (int y = 0; y < out_d; ++y) map_idx[d][y] = (y < in_d) ? y : (in_d - 1);
            continue;
        }
        for (int y = 0; y < out_d; ++y) {
            double x_ori = 0.0;
            uint8_t ex = 0;
            resize_ext_compute_x_ori(coord_mode, y, scales[d], in_d, out_d, r0, r1, &x_ori, &ex);
            extrap_mask[d][y] = ex;
            double rounded = (nearest_mode == 1) ? floor(x_ori + 0.5)
                           : ((nearest_mode == 2) ? floor(x_ori)
                           : ((nearest_mode == 3) ? ceil(x_ori) : ceil(x_ori - 0.5)));
            int idx = double_to_int_sat(rounded);
            if (idx < 0) idx = 0;
            if (idx >= in_d) idx = in_d - 1;
            map_idx[d][y] = idx;
        }
    }

    if (alloc_ok) {
        int round_int = (is_integer_dtype(output->dtype) && output->dtype != DTYPE_BOOL) ? 1 : 0;
        double ev = round_int ? rint((double)extrapolation_value) : (double)extrapolation_value;

        #pragma omp parallel for if(output->size >= TENSOR_OMP_THRESHOLD)
        for (size_t i = 0; i < output->size; ++i) {
            size_t rem = i, flat_in = 0;
            int any_ex = 0;
            for (int d = ndim - 1; d >= 0; --d) {
                int c = (int)(rem % (size_t)output->shape[d]);
                rem /= (size_t)output->shape[d];
                flat_in += (size_t)map_idx[d][c] * in_strides[d];
                any_ex |= (int)extrap_mask[d][c];
            }
            if (any_ex) set_tensor_value_from_float(output, i, ev);
            else copy_tensor_element(output, i, input, flat_in);
        }
    }

    for (int d = 0; d < ndim; ++d) {
        free(map_idx[d]);
        free(extrap_mask[d]);
    }
}

TENSOR_TARGET_CLONES
static double* resize_axis_1d(
    const double* src, int in_w, int out_w, size_t outer, size_t inner,
    double scale_f, double r0, double r1, int coord_mode, int mode,
    double cubic_a, int exclude_outside, double extrap_val, int antialias
) {
    int i_start = 0;
    int n_taps = resize_tap_count(mode, antialias, scale_f, &i_start);
    if (n_taps <= 0) return NULL;

    double* coeffs = (double*)malloc((size_t)out_w * (size_t)n_taps * sizeof(double));
    int* idx_tab = (int*)malloc((size_t)out_w * (size_t)n_taps * sizeof(int));
    uint8_t* extrap = (uint8_t*)calloc((size_t)out_w, sizeof(uint8_t));
    double* dst = (double*)malloc(outer * (size_t)out_w * inner * sizeof(double));
    if (!coeffs || !idx_tab || !extrap || !dst) {
        free(coeffs); free(idx_tab); free(extrap); free(dst);
        return NULL;
    }

    int pad_w = (n_taps + 1) / 2;
    for (int y = 0; y < out_w; ++y) {
        double x_ori = 0.0;
        resize_ext_compute_x_ori(coord_mode, y, scale_f, in_w, out_w, r0, r1, &x_ori, &extrap[y]);
        double xf = floor(x_ori);
        double ratio = (x_ori == xf) ? 1.0 : (x_ori - xf);
        double* c_row = coeffs + (size_t)y * (size_t)n_taps;
        int* i_row = idx_tab + (size_t)y * (size_t)n_taps;
        resize_fill_tap_coeffs(mode, antialias, ratio, scale_f, cubic_a, i_start, n_taps, c_row);

        double x_pad = x_ori + (double)pad_w;
        int64_t p_pad = (int64_t)floor(x_pad);
        double frac = x_pad - (double)p_pad;
        int64_t off = (n_taps % 2 == 0)
            ? ((frac == 0.0) ? -(n_taps / 2) : (-(n_taps / 2) + 1))
            : ((frac <= 0.5) ? -((n_taps - 1) / 2) : (-((n_taps - 1) / 2) + 1));
        int64_t start_raw = p_pad + off - (int64_t)pad_w;

        double c_sum = 0.0;
        for (int t = 0; t < n_taps; ++t) {
            int64_t raw = start_raw + (int64_t)t;
            if (exclude_outside && (raw < 0 || raw >= (int64_t)in_w)) c_row[t] = 0.0;
            c_sum += c_row[t];
            i_row[t] = (raw < 0) ? 0 : ((raw >= (int64_t)in_w) ? (in_w - 1) : (int)raw);
        }
        if (exclude_outside && c_sum != 0.0) {
            double inv = 1.0 / c_sum;
            for (int t = 0; t < n_taps; ++t) c_row[t] *= inv;
        }
    }

    size_t work = outer * (size_t)out_w * inner * (size_t)n_taps;
    #pragma omp parallel for collapse(2) if(work >= TENSOR_OMP_THRESHOLD)
    for (size_t o = 0; o < outer; ++o) {
        for (int y = 0; y < out_w; ++y) {
            double* out_slice = dst + (o * (size_t)out_w + (size_t)y) * inner;
            if (extrap[y]) {
                for (size_t k = 0; k < inner; ++k) out_slice[k] = extrap_val;
                continue;
            }
            const double* in_base = src + o * (size_t)in_w * inner;
            const double* c_row = coeffs + (size_t)y * (size_t)n_taps;
            const int* i_row = idx_tab + (size_t)y * (size_t)n_taps;
            if (inner == 1) {
                double acc = 0.0;
                for (int t = 0; t < n_taps; ++t) acc += c_row[t] * in_base[i_row[t]];
                out_slice[0] = acc;
            } else {
                const double* s0 = in_base + (size_t)i_row[0] * inner;
                double w0 = c_row[0];
                for (size_t k = 0; k < inner; ++k) out_slice[k] = w0 * s0[k];
                for (int t = 1; t < n_taps; ++t) {
                    const double* st = in_base + (size_t)i_row[t] * inner;
                    double wt = c_row[t];
                    if (wt == 0.0) continue;
                    for (size_t k = 0; k < inner; ++k) out_slice[k] += wt * st[k];
                }
            }
        }
    }

    free(coeffs); free(idx_tab); free(extrap);
    return dst;
}

void resize_ext_forward(const Tensor* input, Tensor* output,
                        const double* scales, const double* roi,
                        const int* active_axes, int num_active_axes,
                        int coord_mode, int mode, int nearest_mode,
                        float cubic_coeff_a, int exclude_outside,
                        float extrapolation_value, int antialias) {
    if (!input || !output || !scales || !input->data || !output->data) return;
    int ndim = input->ndim;
    if (ndim <= 0 || ndim > MAX_NDIM || output->ndim != ndim) return;
    if (output->size == 0 || input->size == 0) return;
    for (int d = 0; d < ndim; ++d) {
        if (input->shape[d] <= 0 || output->shape[d] <= 0) return;
    }

    int active_mask[MAX_NDIM] = {0};
    int axis_list[MAX_NDIM];
    int axis_count = 0;
    if (active_axes && num_active_axes > 0) {
        for (int i = 0; i < num_active_axes; ++i) {
            int ax = active_axes[i];
            if (ax >= 0 && ax < ndim) {
                active_mask[ax] = 1;
                axis_list[axis_count++] = ax;
            }
        }
    } else {
        for (int d = 0; d < ndim; ++d) {
            active_mask[d] = 1;
            axis_list[axis_count++] = d;
        }
    }

    if (mode == 0) {
        resize_nearest_ext(input, output, scales, roi, active_mask, coord_mode, nearest_mode, extrapolation_value);
        return;
    }

    double* cur_buf = (double*)malloc(input->size * sizeof(double));
    if (!cur_buf) return;
    if (input->dtype == DTYPE_FLOAT64) {
        memcpy(cur_buf, input->data, input->size * sizeof(double));
    } else if (input->dtype == DTYPE_FLOAT32) {
        const float* sp = (const float*)input->data;
        for (size_t i = 0; i < input->size; ++i) cur_buf[i] = (double)sp[i];
    } else {
        for (size_t i = 0; i < input->size; ++i) cur_buf[i] = get_value_as_double(input, i);
    }

    int cur_shape[MAX_NDIM];
    for (int d = 0; d < ndim; ++d) cur_shape[d] = input->shape[d];

    for (int idx = 0; idx < axis_count; ++idx) {
        int ax = axis_list[idx];
        int in_w = cur_shape[ax], out_w = output->shape[ax];
        double sc = scales[ax];
        double r0 = roi ? roi[ax] : 0.0, r1 = roi ? roi[ndim + ax] : 1.0;
        if (fabs(sc - 1.0) <= 1e-9 && out_w == in_w &&
            (coord_mode != 6 || !roi || (fabs(r0) <= 1e-9 && fabs(r1 - 1.0) <= 1e-9))) {
            continue;
        }
        size_t outer = 1, inner = 1;
        for (int d = 0; d < ax; ++d) outer *= (size_t)cur_shape[d];
        for (int d = ax + 1; d < ndim; ++d) inner *= (size_t)cur_shape[d];

        double* next_buf = resize_axis_1d(
            cur_buf, in_w, out_w, outer, inner, sc, r0, r1, coord_mode, mode,
            (double)cubic_coeff_a, exclude_outside, (double)extrapolation_value, antialias
        );
        free(cur_buf);
        if (!next_buf) return;
        cur_buf = next_buf;
        cur_shape[ax] = out_w;
    }

    if (output->dtype == DTYPE_FLOAT64) {
        memcpy(output->data, cur_buf, output->size * sizeof(double));
    } else if (output->dtype == DTYPE_FLOAT32) {
        float* dp = (float*)output->data;
        for (size_t i = 0; i < output->size; ++i) dp[i] = (float)cur_buf[i];
    } else if (is_integer_dtype(output->dtype) && output->dtype != DTYPE_BOOL) {
        for (size_t i = 0; i < output->size; ++i) set_tensor_value_from_float(output, i, rint(cur_buf[i]));
    } else {
        for (size_t i = 0; i < output->size; ++i) set_tensor_value_from_float(output, i, cur_buf[i]);
    }
    free(cur_buf);
}
