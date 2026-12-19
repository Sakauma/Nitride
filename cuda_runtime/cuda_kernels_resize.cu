#include "cuda_runtime_internal.cuh"

#if defined(__CUDACC__)
static cudaStream_t crt_rsz_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}
#endif

static inline void crt_resize_x_ori(
    int coord_mode, int y_idx, double scale_f, int in_w_int, int out_w_int,
    double r0, double r1, double* out_x, uint8_t* out_extrap
) {
    double y = (double)y_idx, in_w = (double)in_w_int, out_w = scale_f * in_w;
    *out_extrap = 0;
    if (coord_mode == 4) *out_x = (out_w == 1.0) ? 0.0 : (y * (in_w - 1.0) / (out_w - 1.0));
    else if (coord_mode == 1) *out_x = (scale_f != 0.0) ? (y / scale_f) : 0.0;
    else if (coord_mode == 6) {
        double dr = (double)((float)r1 - (float)r0);
        double x = (out_w == 1.0) ? (dr * (in_w - 1.0) * 0.5) : (y * dr * (in_w - 1.0) / (out_w - 1.0));
        x += (double)((float)r0 * (float)(in_w_int - 1));
        *out_x = x;
        *out_extrap = (x < 0.0 || x > in_w - 1.0) ? 1 : 0;
    } else if (coord_mode == 2) *out_x = (out_w == 1.0) ? -0.5 : ((y + 0.5) / scale_f - 0.5);
    else if (coord_mode == 3) *out_x = (y + 0.5) / scale_f;
    else if (coord_mode == 5) {
        double adj = (out_w != 0.0) ? ((double)out_w_int / out_w) : 1.0;
        *out_x = (in_w * 0.5) * (1.0 - adj) + (y + 0.5) / scale_f - 0.5;
    } else *out_x = (y + 0.5) / scale_f - 0.5;
}

static inline double crt_cubic_val(double x, double A) {
    double ax = fabs(x), ax2 = ax * ax, ax3 = ax2 * ax;
    if (ax <= 1.0) return (A + 2.0) * ax3 - (A + 3.0) * ax2 + 1.0;
    if (ax < 2.0) return A * ax3 - 5.0 * A * ax2 + 8.0 * A * ax - 4.0 * A;
    return 0.0;
}

static inline int crt_tap_count(int mode, int antialias, double scale_f, int* out_st) {
    if (mode == 1) {
        if (!antialias) { *out_st = 0; return 2; }
        double s = scale_f < 1.0 ? scale_f : 1.0;
        int st = (int)floor(-1.0 / s) + 1;
        *out_st = st;
        return 2 - 2 * st;
    }
    if (!antialias) { *out_st = -1; return 4; }
    double s = scale_f < 1.0 ? scale_f : 1.0;
    int st = (int)floor(-2.0 / s) + 1;
    *out_st = st;
    return (2 - st) - st;
}

static inline void crt_fill_taps(
    int mode, int antialias, double ratio, double scale_f, double A,
    int i_start, int n_taps, double* dst
) {
    if (mode == 1 && !antialias) { dst[0] = 1.0 - ratio; dst[1] = ratio; return; }
    if (mode == 2 && !antialias) {
        double r1 = ratio + 1.0, omr = 1.0 - ratio, omr1 = omr + 1.0;
        dst[0] = ((A * r1 - 5.0 * A) * r1 + 8.0 * A) * r1 - 4.0 * A;
        dst[1] = ((A + 2.0) * ratio - (A + 3.0)) * ratio * ratio + 1.0;
        dst[2] = ((A + 2.0) * omr - (A + 3.0)) * omr * omr + 1.0;
        dst[3] = ((A * omr1 - 5.0 * A) * omr1 + 8.0 * A) * omr1 - 4.0 * A;
        return;
    }
    double s = scale_f < 1.0 ? scale_f : 1.0, sum = 0.0;
    for (int t = 0; t < n_taps; ++t) {
        double arg = s * ((double)(i_start + t) - ratio);
        double w = (mode == 1) ? fmin(fmax(1.0 - fabs(arg), 0.0), 1.0) : crt_cubic_val(arg, A);
        dst[t] = w;
        sum += w;
    }
    if (sum != 0.0) {
        double inv = 1.0 / sum;
        for (int t = 0; t < n_taps; ++t) dst[t] *= inv;
    }
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_resize_1d_kernel(
    const double* src, double* dst, const double* coeffs, const int* idx_tab, const uint8_t* extrap,
    int in_w, int out_w, size_t outer, size_t inner, int n_taps, double extrap_val
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = outer * (size_t)out_w * inner;
    if (tid >= total) return;
    size_t k = tid % inner;
    size_t tmp = tid / inner;
    int y = (int)(tmp % (size_t)out_w);
    size_t o = tmp / (size_t)out_w;
    if (extrap[y]) {
        dst[tid] = extrap_val;
        return;
    }
    const double* in_base = src + o * (size_t)in_w * inner;
    const double* c_row = coeffs + (size_t)y * (size_t)n_taps;
    const int* i_row = idx_tab + (size_t)y * (size_t)n_taps;
    double acc = 0.0;
    for (int t = 0; t < n_taps; ++t) {
        acc += c_row[t] * in_base[(size_t)i_row[t] * inner + k];
    }
    dst[tid] = acc;
}
#endif

static int crt_is_int_nonbool(DataType dt) {
    switch (dt) {
        case DTYPE_INT8: case DTYPE_UINT8: case DTYPE_INT16: case DTYPE_UINT16:
        case DTYPE_INT32: case DTYPE_UINT32: case DTYPE_INT64: case DTYPE_UINT64:
            return 1;
        default:
            return 0;
    }
}

extern "C" {

void resize_ext_forward(const Tensor* input, Tensor* output,
                        const double* scales, const double* roi,
                        const int* active_axes, int num_active_axes,
                        int coord_mode, int mode, int nearest_mode,
                        float cubic_coeff_a, int exclude_outside,
                        float extrapolation_value, int antialias) {
    if (!input || !output || !scales || !input->data || !output->data) return;
    int ndim = input->ndim;
    if (ndim <= 0 || ndim > CUDA_RT_MAX_NDIM || output->ndim != ndim) return;
    if (output->size == 0 || input->size == 0) return;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    void* dout = crt_prepare_output(1, output);
    if (!din || !dout) return;

    int active_mask[CUDA_RT_MAX_NDIM] = {0};
    int axis_list[CUDA_RT_MAX_NDIM];
    int axis_count = 0;
    if (active_axes && num_active_axes > 0) {
        for (int i = 0; i < num_active_axes; ++i) {
            int ax = active_axes[i];
            if (ax >= 0 && ax < ndim) { active_mask[ax] = 1; axis_list[axis_count++] = ax; }
        }
    } else {
        for (int d = 0; d < ndim; ++d) { active_mask[d] = 1; axis_list[axis_count++] = d; }
    }

    size_t eb_in = crt_dtype_bytes(input->dtype), eb_out = crt_dtype_bytes(output->dtype);
    std::vector<uint8_t> hin(input->size * eb_in);
    std::vector<uint8_t> hout(output->size * eb_out);
    crt_raw_d2h(hin.data(), din, hin.size());

    if (mode == 0) {
        std::vector<std::vector<int>> map_idx(ndim);
        std::vector<std::vector<uint8_t>> ex_mask(ndim);
        size_t in_strides[CUDA_RT_MAX_NDIM] = {0};
        in_strides[ndim - 1] = 1;
        for (int d = ndim - 2; d >= 0; --d) in_strides[d] = in_strides[d + 1] * (size_t)input->shape[d + 1];

        for (int d = 0; d < ndim; ++d) {
            int out_d = output->shape[d], in_d = input->shape[d];
            map_idx[d].resize((size_t)out_d);
            ex_mask[d].assign((size_t)out_d, 0);
            double r0 = roi ? roi[d] : 0.0, r1 = roi ? roi[ndim + d] : 1.0;
            if (!active_mask[d]) {
                for (int y = 0; y < out_d; ++y) map_idx[d][(size_t)y] = y < in_d ? y : (in_d - 1);
                continue;
            }
            for (int y = 0; y < out_d; ++y) {
                double x_ori = 0.0; uint8_t ex = 0;
                crt_resize_x_ori(coord_mode, y, scales[d], in_d, out_d, r0, r1, &x_ori, &ex);
                ex_mask[d][(size_t)y] = ex;
                double rd = (nearest_mode == 1) ? floor(x_ori + 0.5)
                          : ((nearest_mode == 2) ? floor(x_ori)
                          : ((nearest_mode == 3) ? ceil(x_ori) : ceil(x_ori - 0.5)));
                int64_t idx = crt_sat_i64(rd);
                if (idx < 0) idx = 0;
                if (idx >= in_d) idx = in_d - 1;
                map_idx[d][(size_t)y] = (int)idx;
            }
        }

        double ev = crt_is_int_nonbool(output->dtype) ? rint((double)extrapolation_value) : (double)extrapolation_value;
        for (size_t i = 0; i < output->size; ++i) {
            size_t rem = i, flat_in = 0;
            int any_ex = 0;
            for (int d = ndim - 1; d >= 0; --d) {
                int c = (int)(rem % (size_t)output->shape[d]);
                rem /= (size_t)output->shape[d];
                flat_in += (size_t)map_idx[d][(size_t)c] * in_strides[d];
                any_ex |= (int)ex_mask[d][(size_t)c];
            }
            if (any_ex) crt_write_from_double(hout.data(), (int)output->dtype, i, ev);
            else if (input->dtype == output->dtype) memcpy(hout.data() + i * eb_out, hin.data() + flat_in * eb_in, eb_out);
            else crt_write_from_double(hout.data(), (int)output->dtype, i, crt_read_as_double(hin.data(), (int)input->dtype, flat_in));
        }
        crt_raw_h2d(dout, hout.data(), hout.size());
        crt_download_output(output, dout);
        return;
    }

    std::vector<double> cur_buf(input->size);
    for (size_t i = 0; i < input->size; ++i) cur_buf[i] = crt_read_as_double(hin.data(), (int)input->dtype, i);
    int cur_shape[CUDA_RT_MAX_NDIM];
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

        int i_start = 0;
        int n_taps = crt_tap_count(mode, antialias, sc, &i_start);
        std::vector<double> coeffs((size_t)out_w * (size_t)n_taps);
        std::vector<int> idx_tab((size_t)out_w * (size_t)n_taps);
        std::vector<uint8_t> extrap((size_t)out_w, 0);
        int pad_w = (n_taps + 1) / 2;

        for (int y = 0; y < out_w; ++y) {
            double x_ori = 0.0;
            crt_resize_x_ori(coord_mode, y, sc, in_w, out_w, r0, r1, &x_ori, &extrap[(size_t)y]);
            double xf = floor(x_ori);
            double ratio = (x_ori == xf) ? 1.0 : (x_ori - xf);
            double* c_row = coeffs.data() + (size_t)y * (size_t)n_taps;
            int* i_row = idx_tab.data() + (size_t)y * (size_t)n_taps;
            crt_fill_taps(mode, antialias, ratio, sc, (double)cubic_coeff_a, i_start, n_taps, c_row);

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

        size_t next_sz = outer * (size_t)out_w * inner;
        std::vector<double> next_buf(next_sz);
#if defined(__CUDACC__)
        void* d_src = crt_acquire_scratch(6, cur_buf.size() * sizeof(double));
        void* d_dst = crt_acquire_scratch(7, next_sz * sizeof(double));
        void* d_cf = crt_acquire_scratch(8, coeffs.size() * sizeof(double));
        void* d_id = crt_acquire_scratch(9, idx_tab.size() * sizeof(int));
        void* d_ex = crt_acquire_scratch(10, extrap.size() * sizeof(uint8_t));
        crt_raw_h2d(d_src, cur_buf.data(), cur_buf.size() * sizeof(double));
        crt_raw_h2d(d_cf, coeffs.data(), coeffs.size() * sizeof(double));
        crt_raw_h2d(d_id, idx_tab.data(), idx_tab.size() * sizeof(int));
        crt_raw_h2d(d_ex, extrap.data(), extrap.size() * sizeof(uint8_t));
        int threads = 256;
        int blocks = (int)((next_sz + (size_t)threads - 1) / (size_t)threads);
        crt_resize_1d_kernel<<<blocks, threads, 0, crt_rsz_stream(ws)>>>(
            (const double*)d_src, (double*)d_dst, (const double*)d_cf, (const int*)d_id, (const uint8_t*)d_ex,
            in_w, out_w, outer, inner, n_taps, (double)extrapolation_value
        );
        crt_raw_d2h(next_buf.data(), d_dst, next_sz * sizeof(double));
#else
        for (size_t o = 0; o < outer; ++o) {
            for (int y = 0; y < out_w; ++y) {
                double* out_sl = next_buf.data() + (o * (size_t)out_w + (size_t)y) * inner;
                if (extrap[(size_t)y]) {
                    for (size_t k = 0; k < inner; ++k) out_sl[k] = (double)extrapolation_value;
                    continue;
                }
                const double* in_base = cur_buf.data() + o * (size_t)in_w * inner;
                const double* c_row = coeffs.data() + (size_t)y * (size_t)n_taps;
                const int* i_row = idx_tab.data() + (size_t)y * (size_t)n_taps;
                for (size_t k = 0; k < inner; ++k) {
                    double acc = 0.0;
                    for (int t = 0; t < n_taps; ++t) acc += c_row[t] * in_base[(size_t)i_row[t] * inner + k];
                    out_sl[k] = acc;
                }
            }
        }
#endif
        cur_buf.swap(next_buf);
        cur_shape[ax] = out_w;
    }

    int round_int = crt_is_int_nonbool(output->dtype);
    for (size_t i = 0; i < output->size; ++i) {
        double v = round_int ? rint(cur_buf[i]) : cur_buf[i];
        crt_write_from_double(hout.data(), (int)output->dtype, i, v);
    }
    crt_raw_h2d(dout, hout.data(), hout.size());
    crt_download_output(output, dout);
}

void resize_forward(const Tensor* input, Tensor* output, float* scales, int coord_mode, int mode, int nearest_mode) {
    if (!input || !output || !scales) return;
    double sc[CUDA_RT_MAX_NDIM] = {0};
    for (int d = 0; d < input->ndim && d < CUDA_RT_MAX_NDIM; ++d) sc[d] = (double)scales[d];
    resize_ext_forward(input, output, sc, nullptr, nullptr, 0, coord_mode, mode, nearest_mode, -0.75f, 0, 0.0f, 0);
}

}
