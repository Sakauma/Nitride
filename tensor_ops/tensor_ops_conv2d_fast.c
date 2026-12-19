#include "tensor_ops_internal.h"

static inline void conv2d_valid_ow_range(
    int in_w,
    int out_w,
    int stride_w,
    int pad_left,
    int kw_offset,
    int* ow_start_out,
    int* ow_end_out
) {
    int min_in = kw_offset - pad_left;
    int ow_s = 0;
    if (min_in < 0) {
        ow_s = (-min_in + stride_w - 1) / stride_w;
    }
    int ow_e = out_w;
    int max_rem = in_w - 1 - min_in;
    if (max_rem < 0) {
        ow_e = 0;
    } else {
        int lim = max_rem / stride_w + 1;
        if (lim < ow_e) ow_e = lim;
    }
    if (ow_s > ow_e) ow_s = ow_e;
    *ow_start_out = ow_s;
    *ow_end_out = ow_e;
}

TENSOR_TARGET_CLONES
static void conv2d_oc4_block_f32(
    const float* __restrict x_group_base,
    const float* __restrict w_base,
    float* __restrict y_base,
    float b0,
    float b1,
    float b2,
    float b3,
    int in_c_per_group,
    int in_h,
    int in_w,
    int k_h,
    int k_w,
    int out_h,
    int out_w,
    int pad_top,
    int pad_left,
    int stride_h,
    int stride_w,
    int dilation_h,
    int dilation_w
) {
    size_t x_plane = (size_t)in_h * (size_t)in_w;
    size_t w_plane = (size_t)k_h * (size_t)k_w;
    size_t w_oc_stride = (size_t)in_c_per_group * w_plane;
    size_t y_plane = (size_t)out_h * (size_t)out_w;

    const float* __restrict w0_base = w_base;
    const float* __restrict w1_base = w_base + w_oc_stride;
    const float* __restrict w2_base = w_base + 2 * w_oc_stride;
    const float* __restrict w3_base = w_base + 3 * w_oc_stride;

    for (int oh = 0; oh < out_h; ++oh) {
        float* __restrict y0 = y_base + (size_t)oh * (size_t)out_w;
        float* __restrict y1 = y0 + y_plane;
        float* __restrict y2 = y0 + 2 * y_plane;
        float* __restrict y3 = y0 + 3 * y_plane;

        for (int ow = 0; ow < out_w; ++ow) {
            y0[ow] = b0;
            y1[ow] = b1;
            y2[ow] = b2;
            y3[ow] = b3;
        }

        int base_h = oh * stride_h - pad_top;
        int kh_start = (base_h < 0) ? ((-base_h + dilation_h - 1) / dilation_h) : 0;
        int kh_end = k_h;
        if (base_h + (k_h - 1) * dilation_h >= in_h) {
            int max_steps = in_h - 1 - base_h;
            kh_end = (max_steps < 0) ? 0 : (max_steps / dilation_h + 1);
            if (kh_end > k_h) kh_end = k_h;
        }
        if (kh_start >= kh_end) continue;

        for (int ic = 0; ic < in_c_per_group; ++ic) {
            const float* __restrict x_c = x_group_base + (size_t)ic * x_plane;
            size_t w_ic_off = (size_t)ic * w_plane;
            for (int kh = kh_start; kh < kh_end; ++kh) {
                int h_in = base_h + kh * dilation_h;
                const float* __restrict x_row = x_c + (size_t)h_in * (size_t)in_w;
                size_t w_row_off = w_ic_off + (size_t)kh * (size_t)k_w;
                const float* __restrict wr0 = w0_base + w_row_off;
                const float* __restrict wr1 = w1_base + w_row_off;
                const float* __restrict wr2 = w2_base + w_row_off;
                const float* __restrict wr3 = w3_base + w_row_off;

                for (int kw = 0; kw < k_w; ++kw) {
                    int kw_off = kw * dilation_w;
                    int ow_s = 0, ow_e = 0;
                    conv2d_valid_ow_range(in_w, out_w, stride_w, pad_left, kw_off, &ow_s, &ow_e);
                    int span = ow_e - ow_s;
                    if (span <= 0) continue;

                    float fv0 = wr0[kw], fv1 = wr1[kw], fv2 = wr2[kw], fv3 = wr3[kw];
                    float* __restrict p0 = y0 + ow_s;
                    float* __restrict p1 = y1 + ow_s;
                    float* __restrict p2 = y2 + ow_s;
                    float* __restrict p3 = y3 + ow_s;

                    if (stride_w == 1) {
                        const float* __restrict xp = x_row + (ow_s - pad_left + kw_off);
                        for (int s = 0; s < span; ++s) {
                            float xv = xp[s];
                            p0[s] += xv * fv0;
                            p1[s] += xv * fv1;
                            p2[s] += xv * fv2;
                            p3[s] += xv * fv3;
                        }
                    } else {
                        int x_idx = ow_s * stride_w - pad_left + kw_off;
                        for (int s = 0; s < span; ++s) {
                            float xv = x_row[x_idx + s * stride_w];
                            p0[s] += xv * fv0;
                            p1[s] += xv * fv1;
                            p2[s] += xv * fv2;
                            p3[s] += xv * fv3;
                        }
                    }
                }
            }
        }
    }
}

TENSOR_TARGET_CLONES
static void conv2d_oc1_block_f32(
    const float* __restrict x_group_base,
    const float* __restrict w0_base,
    float* __restrict y_base,
    float b0,
    int in_c_per_group,
    int in_h,
    int in_w,
    int k_h,
    int k_w,
    int out_h,
    int out_w,
    int pad_top,
    int pad_left,
    int stride_h,
    int stride_w,
    int dilation_h,
    int dilation_w
) {
    size_t x_plane = (size_t)in_h * (size_t)in_w;
    size_t w_plane = (size_t)k_h * (size_t)k_w;

    for (int oh = 0; oh < out_h; ++oh) {
        float* __restrict y0 = y_base + (size_t)oh * (size_t)out_w;
        for (int ow = 0; ow < out_w; ++ow) y0[ow] = b0;

        int base_h = oh * stride_h - pad_top;
        int kh_start = (base_h < 0) ? ((-base_h + dilation_h - 1) / dilation_h) : 0;
        int kh_end = k_h;
        if (base_h + (k_h - 1) * dilation_h >= in_h) {
            int max_steps = in_h - 1 - base_h;
            kh_end = (max_steps < 0) ? 0 : (max_steps / dilation_h + 1);
            if (kh_end > k_h) kh_end = k_h;
        }
        if (kh_start >= kh_end) continue;

        for (int ic = 0; ic < in_c_per_group; ++ic) {
            const float* __restrict x_c = x_group_base + (size_t)ic * x_plane;
            size_t w_ic_off = (size_t)ic * w_plane;
            for (int kh = kh_start; kh < kh_end; ++kh) {
                const float* __restrict x_row = x_c + (size_t)(base_h + kh * dilation_h) * (size_t)in_w;
                const float* __restrict wr0 = w0_base + w_ic_off + (size_t)kh * (size_t)k_w;
                for (int kw = 0; kw < k_w; ++kw) {
                    int kw_off = kw * dilation_w;
                    int ow_s = 0, ow_e = 0;
                    conv2d_valid_ow_range(in_w, out_w, stride_w, pad_left, kw_off, &ow_s, &ow_e);
                    int span = ow_e - ow_s;
                    if (span <= 0) continue;
                    float fv0 = wr0[kw];
                    float* __restrict p0 = y0 + ow_s;
                    if (stride_w == 1) {
                        const float* __restrict xp = x_row + (ow_s - pad_left + kw_off);
                        for (int s = 0; s < span; ++s) p0[s] += xp[s] * fv0;
                    } else {
                        int x_idx = ow_s * stride_w - pad_left + kw_off;
                        for (int s = 0; s < span; ++s) p0[s] += x_row[x_idx + s * stride_w] * fv0;
                    }
                }
            }
        }
    }
}

int try_conv2d_f32_fast(const Tensor* X, const Tensor* W, const Tensor* B, Tensor* Y, const ConvParams* params) {
    if (X->dtype != DTYPE_FLOAT32 || W->dtype != DTYPE_FLOAT32 || Y->dtype != DTYPE_FLOAT32) return 0;
    if (B && B->data && B->dtype != DTYPE_FLOAT32) return 0;

    int batch = X->shape[0];
    int in_c = X->shape[1];
    int in_h = X->shape[2];
    int in_w = X->shape[3];
    int out_c = W->shape[0];
    int k_h = W->shape[2];
    int k_w = W->shape[3];
    int out_h = Y->shape[2];
    int out_w = Y->shape[3];
    int group = params->group;
    int in_c_per_group = in_c / group;
    int out_c_per_group = out_c / group;

    const float* px = (const float*)X->data;
    const float* pw = (const float*)W->data;
    const float* pb = (B && B->data) ? (const float*)B->data : NULL;
    float* py = (float*)Y->data;

    size_t x_plane = (size_t)in_h * (size_t)in_w;
    size_t w_oc_stride = (size_t)in_c_per_group * (size_t)k_h * (size_t)k_w;
    size_t y_plane = (size_t)out_h * (size_t)out_w;
    size_t work = Y->size * (size_t)in_c_per_group * (size_t)k_h * (size_t)k_w;

    int blocks_per_group = (out_c_per_group + 3) / 4;
    int total_tasks = batch * group * blocks_per_group;

    #pragma omp parallel for schedule(static) if(work >= 32768 && total_tasks > 1)
    for (int task = 0; task < total_tasks; ++task) {
        int n = task / (group * blocks_per_group);
        int rem = task % (group * blocks_per_group);
        int g = rem / blocks_per_group;
        int blk = rem % blocks_per_group;
        int oc_local = blk * 4;
        int m = g * out_c_per_group + oc_local;
        int count = (oc_local + 4 <= out_c_per_group) ? 4 : (out_c_per_group - oc_local);

        const float* x_group_base = px + ((size_t)n * (size_t)in_c + (size_t)(g * in_c_per_group)) * x_plane;
        if (count == 4) {
            float b0 = (pb && (size_t)(m + 0) < B->size) ? pb[m + 0] : 0.0f;
            float b1 = (pb && (size_t)(m + 1) < B->size) ? pb[m + 1] : 0.0f;
            float b2 = (pb && (size_t)(m + 2) < B->size) ? pb[m + 2] : 0.0f;
            float b3 = (pb && (size_t)(m + 3) < B->size) ? pb[m + 3] : 0.0f;
            conv2d_oc4_block_f32(
                x_group_base,
                pw + (size_t)m * w_oc_stride,
                py + ((size_t)n * (size_t)out_c + (size_t)m) * y_plane,
                b0, b1, b2, b3,
                in_c_per_group, in_h, in_w, k_h, k_w, out_h, out_w,
                params->pads[0], params->pads[1],
                params->strides[0], params->strides[1],
                params->dilations[0], params->dilations[1]
            );
        } else {
            for (int r = 0; r < count; ++r) {
                int mr = m + r;
                float br = (pb && (size_t)mr < B->size) ? pb[mr] : 0.0f;
                conv2d_oc1_block_f32(
                    x_group_base,
                    pw + (size_t)mr * w_oc_stride,
                    py + ((size_t)n * (size_t)out_c + (size_t)mr) * y_plane,
                    br,
                    in_c_per_group, in_h, in_w, k_h, k_w, out_h, out_w,
                    params->pads[0], params->pads[1],
                    params->strides[0], params->strides[1],
                    params->dilations[0], params->dilations[1]
                );
            }
        }
    }
    return 1;
}
