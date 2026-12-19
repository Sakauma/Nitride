#ifndef TENSOR_OPS_INTERNAL_RESIZE_EXT_H
#define TENSOR_OPS_INTERNAL_RESIZE_EXT_H

#include "../tensor_ops_internal.h"

static inline void resize_ext_compute_x_ori(
    int coord_mode, int y_idx, double scale_f, int in_w_int, int out_w_int,
    double roi_start, double roi_end, double* out_x, uint8_t* out_extrap
) {
    double y = (double)y_idx;
    double in_w = (double)in_w_int;
    double out_w = scale_f * in_w;
    *out_extrap = 0;
    if (coord_mode == 4) {
        *out_x = (out_w == 1.0) ? 0.0 : (y * (in_w - 1.0) / (out_w - 1.0));
    } else if (coord_mode == 1) {
        *out_x = (scale_f != 0.0) ? (y / scale_f) : 0.0;
    } else if (coord_mode == 6) {
        double dr = (double)((float)roi_end - (float)roi_start);
        double x_ori = (out_w == 1.0)
            ? (dr * (in_w - 1.0) * 0.5)
            : (y * dr * (in_w - 1.0) / (out_w - 1.0));
        x_ori += (double)((float)roi_start * (float)(in_w_int - 1));
        *out_x = x_ori;
        *out_extrap = (x_ori < 0.0 || x_ori > in_w - 1.0) ? 1 : 0;
    } else if (coord_mode == 2) {
        *out_x = (out_w == 1.0) ? -0.5 : ((y + 0.5) / scale_f - 0.5);
    } else if (coord_mode == 3) {
        *out_x = (y + 0.5) / scale_f;
    } else if (coord_mode == 5) {
        double adj = (out_w != 0.0) ? ((double)out_w_int / out_w) : 1.0;
        double off = (in_w * 0.5) * (1.0 - adj);
        *out_x = off + (y + 0.5) / scale_f - 0.5;
    } else {
        *out_x = (y + 0.5) / scale_f - 0.5;
    }
}

static inline double resize_cubic_kernel_val(double x, double A) {
    double ax = fabs(x);
    double ax2 = ax * ax;
    double ax3 = ax2 * ax;
    if (ax <= 1.0) return (A + 2.0) * ax3 - (A + 3.0) * ax2 + 1.0;
    if (ax < 2.0) return A * ax3 - 5.0 * A * ax2 + 8.0 * A * ax - 4.0 * A;
    return 0.0;
}

static inline int resize_tap_count(int mode, int antialias, double scale_f, int* out_i_start) {
    if (mode == 1) {
        if (!antialias) {
            *out_i_start = 0;
            return 2;
        }
        double s = (scale_f < 1.0) ? scale_f : 1.0;
        int st = (int)floor(-1.0 / s) + 1;
        *out_i_start = st;
        return 2 - 2 * st;
    }
    if (!antialias) {
        *out_i_start = -1;
        return 4;
    }
    double s = (scale_f < 1.0) ? scale_f : 1.0;
    int st = (int)floor(-2.0 / s) + 1;
    *out_i_start = st;
    return (2 - st) - st;
}

static inline void resize_fill_tap_coeffs(
    int mode, int antialias, double ratio, double scale_f, double A,
    int i_start, int n_taps, double* dst
) {
    if (mode == 1 && !antialias) {
        dst[0] = 1.0 - ratio;
        dst[1] = ratio;
        return;
    }
    if (mode == 2 && !antialias) {
        double r1 = ratio + 1.0, omr = 1.0 - ratio, omr1 = omr + 1.0;
        dst[0] = ((A * r1 - 5.0 * A) * r1 + 8.0 * A) * r1 - 4.0 * A;
        dst[1] = ((A + 2.0) * ratio - (A + 3.0)) * ratio * ratio + 1.0;
        dst[2] = ((A + 2.0) * omr - (A + 3.0)) * omr * omr + 1.0;
        dst[3] = ((A * omr1 - 5.0 * A) * omr1 + 8.0 * A) * omr1 - 4.0 * A;
        return;
    }
    double s = (scale_f < 1.0) ? scale_f : 1.0;
    double sum = 0.0;
    for (int t = 0; t < n_taps; ++t) {
        double arg = s * ((double)(i_start + t) - ratio);
        double w = (mode == 1) ? fmin(fmax(1.0 - fabs(arg), 0.0), 1.0) : resize_cubic_kernel_val(arg, A);
        dst[t] = w;
        sum += w;
    }
    if (sum != 0.0) {
        double inv = 1.0 / sum;
        for (int t = 0; t < n_taps; ++t) dst[t] *= inv;
    }
}

#endif
