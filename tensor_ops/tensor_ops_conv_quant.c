#include "tensor_ops_internal.h"

static inline size_t conv_quant_param_idx(
    const Tensor* P, size_t full_idx, size_t full_size, int channel_idx
) {
    if (!P || P->size <= 1) return 0;
    if (P->size == full_size) return full_idx;
    return (size_t)channel_idx % P->size;
}

void conv_integer_forward(const Tensor* X, const Tensor* W,
                          const Tensor* XZeroPoint, const Tensor* WZeroPoint,
                          Tensor* Y, ConvParams* params) {
    if (!X || !W || !Y || !params || !X->data || !W->data || !Y->data) return;
    if (!params->pads || !params->strides || !params->dilations) return;
    if (X->ndim != 4 || W->ndim != 4 || Y->ndim != 4) return;

    int batch = X->shape[0];
    int in_c  = X->shape[1];
    int in_h  = X->shape[2];
    int in_w  = X->shape[3];
    int out_c = W->shape[0];
    int k_h   = W->shape[2];
    int k_w   = W->shape[3];
    int out_h = Y->shape[2];
    int out_w = Y->shape[3];

    int pad_top = params->pads[0];
    int pad_left = params->pads[1];
    int stride_h = params->strides[0];
    int stride_w = params->strides[1];
    int dilation_h = params->dilations[0];
    int dilation_w = params->dilations[1];
    int group = params->group;
    if (group <= 0 || in_c % group != 0 || out_c % group != 0) return;
    if (Y->size == 0) return;

    int in_c_per_group = in_c / group;
    int out_c_per_group = out_c / group;
    if (W->shape[1] != in_c_per_group) return;

    #pragma omp parallel for collapse(2) if(Y->size >= 4096)
    for (int n = 0; n < batch; n++) {
        for (int m = 0; m < out_c; m++) {
            int g = m / out_c_per_group;
            for (int oh = 0; oh < out_h; oh++) {
                for (int ow = 0; ow < out_w; ow++) {
                    int64_t sum = 0;
                    for (int ic_g = 0; ic_g < in_c_per_group; ic_g++) {
                        int ic = g * in_c_per_group + ic_g;
                        for (int kh = 0; kh < k_h; kh++) {
                            int h_in = oh * stride_h + kh * dilation_h - pad_top;
                            if (h_in < 0 || h_in >= in_h) continue;
                            for (int kw = 0; kw < k_w; kw++) {
                                int w_in = ow * stride_w + kw * dilation_w - pad_left;
                                if (w_in < 0 || w_in >= in_w) continue;

                                size_t x_idx = (((size_t)n * (size_t)in_c + (size_t)ic) * (size_t)in_h + (size_t)h_in) * (size_t)in_w + (size_t)w_in;
                                size_t w_idx = (((size_t)m * (size_t)in_c_per_group + (size_t)ic_g) * (size_t)k_h + (size_t)kh) * (size_t)k_w + (size_t)kw;

                                int64_t x_val = get_value_as_int64(X, x_idx);
                                int64_t w_val = get_value_as_int64(W, w_idx);
                                int64_t x_zp = (XZeroPoint && XZeroPoint->data && XZeroPoint->size > 0)
                                    ? get_value_as_int64(XZeroPoint, conv_quant_param_idx(XZeroPoint, x_idx, X->size, ic))
                                    : 0;
                                int64_t w_zp = (WZeroPoint && WZeroPoint->data && WZeroPoint->size > 0)
                                    ? get_value_as_int64(WZeroPoint, conv_quant_param_idx(WZeroPoint, w_idx, W->size, m))
                                    : 0;
                                sum += (x_val - x_zp) * (w_val - w_zp);
                            }
                        }
                    }

                    size_t y_idx = (((size_t)n * (size_t)out_c + (size_t)m) * (size_t)out_h + (size_t)oh) * (size_t)out_w + (size_t)ow;
                    if (Y->dtype == DTYPE_INT32) {
                        ((int32_t*)Y->data)[y_idx] = (int32_t)sum;
                    } else {
                        set_tensor_value_from_int(Y, y_idx, sum);
                    }
                }
            }
        }
    }
}

void qlinear_conv_forward(const Tensor* X, const Tensor* XScale, const Tensor* XZeroPoint,
                          const Tensor* W, const Tensor* WScale, const Tensor* WZeroPoint,
                          const Tensor* YScale, const Tensor* YZeroPoint,
                          const Tensor* Bias, Tensor* Y, ConvParams* params) {
    if (!X || !XScale || !W || !WScale || !YScale || !YZeroPoint || !Y || !params) return;
    if (!X->data || !XScale->data || !W->data || !WScale->data || !YScale->data || !YZeroPoint->data || !Y->data) return;
    if (!params->pads || !params->strides || !params->dilations) return;
    if (X->ndim != 4 || W->ndim != 4 || Y->ndim != 4) return;

    int batch = X->shape[0];
    int in_c  = X->shape[1];
    int in_h  = X->shape[2];
    int in_w  = X->shape[3];
    int out_c = W->shape[0];
    int k_h   = W->shape[2];
    int k_w   = W->shape[3];
    int out_h = Y->shape[2];
    int out_w = Y->shape[3];

    int pad_top = params->pads[0];
    int pad_left = params->pads[1];
    int stride_h = params->strides[0];
    int stride_w = params->strides[1];
    int dilation_h = params->dilations[0];
    int dilation_w = params->dilations[1];
    int group = params->group;
    if (group <= 0 || in_c % group != 0 || out_c % group != 0) return;
    if (Y->size == 0) return;

    int in_c_per_group = in_c / group;
    int out_c_per_group = out_c / group;
    if (W->shape[1] != in_c_per_group) return;

    #pragma omp parallel for collapse(2) if(Y->size >= 4096)
    for (int n = 0; n < batch; n++) {
        for (int m = 0; m < out_c; m++) {
            int g = m / out_c_per_group;
            size_t w_channel_base = (size_t)m * (size_t)in_c_per_group * (size_t)k_h * (size_t)k_w;
            double w_scale = get_value_as_double(WScale, conv_quant_param_idx(WScale, w_channel_base, W->size, m));
            int64_t bias = (Bias && Bias->data && (size_t)m < Bias->size) ? get_value_as_int64(Bias, (size_t)m) : 0;

            for (int oh = 0; oh < out_h; oh++) {
                for (int ow = 0; ow < out_w; ow++) {
                    int64_t acc = 0;
                    for (int ic_g = 0; ic_g < in_c_per_group; ic_g++) {
                        int ic = g * in_c_per_group + ic_g;
                        for (int kh = 0; kh < k_h; kh++) {
                            int h_in = oh * stride_h + kh * dilation_h - pad_top;
                            if (h_in < 0 || h_in >= in_h) continue;
                            for (int kw = 0; kw < k_w; kw++) {
                                int w_in = ow * stride_w + kw * dilation_w - pad_left;
                                if (w_in < 0 || w_in >= in_w) continue;

                                size_t x_idx = (((size_t)n * (size_t)in_c + (size_t)ic) * (size_t)in_h + (size_t)h_in) * (size_t)in_w + (size_t)w_in;
                                size_t w_idx = (((size_t)m * (size_t)in_c_per_group + (size_t)ic_g) * (size_t)k_h + (size_t)kh) * (size_t)k_w + (size_t)kw;

                                int64_t x_val = get_value_as_int64(X, x_idx);
                                int64_t w_val = get_value_as_int64(W, w_idx);
                                int64_t x_zp = (XZeroPoint && XZeroPoint->data && XZeroPoint->size > 0)
                                    ? get_value_as_int64(XZeroPoint, conv_quant_param_idx(XZeroPoint, x_idx, X->size, ic))
                                    : 0;
                                int64_t w_zp = (WZeroPoint && WZeroPoint->data && WZeroPoint->size > 0)
                                    ? get_value_as_int64(WZeroPoint, conv_quant_param_idx(WZeroPoint, w_idx, W->size, m))
                                    : 0;
                                acc += (x_val - x_zp) * (w_val - w_zp);
                            }
                        }
                    }

                    size_t y_idx = (((size_t)n * (size_t)out_c + (size_t)m) * (size_t)out_h + (size_t)oh) * (size_t)out_w + (size_t)ow;
                    double x_scale = get_value_as_double(XScale, 0);
                    double y_scale = get_value_as_double(YScale, conv_quant_param_idx(YScale, y_idx, Y->size, m));
                    double y_zp = get_value_as_double(YZeroPoint, conv_quant_param_idx(YZeroPoint, y_idx, Y->size, m));
                    double q = (y_scale != 0.0)
                        ? nearbyint(((double)(acc + bias) * x_scale * w_scale) / y_scale + y_zp)
                        : y_zp;
                    set_tensor_value_from_float(Y, y_idx, q);
                }
            }
        }
    }
}
